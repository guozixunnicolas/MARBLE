"""
madmom's DBN beat tracker as MARBLE's beat-tracking probe runs it (DBNBeatTrackingProcessor(fps=label_freq): offline
Viterbi decoding with madmom's defaults, then each beat moved to the highest activation of its beat range), for many
activation sequences at once, on the GPU.

The model is madmom's own: its state space, transition model and observation model are read from a
DBNBeatTrackingProcessor, and the log densities come from its observation model. The Viterbi recursion adds and
compares in float64 in the order of madmom's kernel (hmm_numba._viterbi_kernel), and breaks ties the same way, so
the beats are madmom's.

The state space has one state per frame of a beat period at every tempo (interval) between 55 and 215 BPM: 1,449
states in 42 intervals at 50 fps. Within a beat each state has one predecessor, the state before it; the first state
of each interval is reached from the last state of every interval close enough in tempo. So a Viterbi step is a
shift of all states plus a [intervals x intervals] max over tempo changes, and only the first states need
back-pointers.
"""
from functools import lru_cache

import numpy as np
import torch

from marble.tasks.GTZANBeatTracking.madmom.beats import DBNBeatTrackingProcessor


class BatchedDBN:
    """madmom's DBNBeatTrackingProcessor(fps=fps) for a batch of activation sequences (see the module docstring)."""

    def __init__(self, fps: int):
        """
        Input:
            fps: frames per second of the activations (MARBLE: the task's label_freq)
        """
        dbn = DBNBeatTrackingProcessor(fps=fps)
        if dbn.threshold or not dbn.correct:
            raise ValueError("only madmom's defaults (threshold 0, correct True) are implemented")
        space, transitions, self.observations = dbn.st, dbn.tm, dbn.om
        first, last = space.first_states, space.last_states             # [I] first / last state of each interval
        pointers, prev, log_p = transitions.pointers, transitions.states, transitions.log_probabilities
        within = np.setdiff1d(np.arange(space.num_states), first)       # states inside a beat
        if not (np.all(pointers[within + 1] - pointers[within] == 1) and np.all(prev[pointers[within]] == within - 1)
                and np.all(log_p[pointers[within]] == 0)):
            raise ValueError("expected one predecessor (the previous state, probability 1) inside a beat")
        log_tempo = np.full((len(last), len(first)), -np.inf)          # [from interval, to interval]
        for j, state in enumerate(first):
            sources = prev[pointers[state]:pointers[state + 1]]
            if not (np.isin(sources, last).all() and np.all(np.diff(sources) > 0)):
                raise ValueError("expected tempo changes from last states, in increasing order")
            log_tempo[np.searchsorted(last, sources), j] = log_p[pointers[state]:pointers[state + 1]]
        first_index = np.full(space.num_states, -1)
        first_index[first] = np.arange(len(first))
        beat_states = self.observations.pointers == 1                    # the beat range of each beat period
        self.cpu = {
            "first": torch.as_tensor(first, dtype=torch.long), "last": torch.as_tensor(last, dtype=torch.long),
            "log_tempo": torch.as_tensor(log_tempo), "first_index": torch.as_tensor(first_index),
            "density_index": torch.as_tensor(self.observations.pointers, dtype=torch.long),
            "beat_states": torch.as_tensor(beat_states),
            "init": torch.as_tensor(np.log(np.ones(space.num_states) / space.num_states)),     # madmom's uniform
        }
        self.on_device = {}
        # Fewest frames between two consecutive beats: from a beat at the end of one beat range to the start of the
        # next, a period later
        ranges = np.add.reduceat(beat_states.astype(int), first)        # beat-range states of each interval
        self.min_beat_gap = int(np.min(space.intervals - ranges + 1))

    def tensors(self, device: torch.device) -> dict:
        """The model's tensors on a device (copied once per device)."""
        if device not in self.on_device:
            self.on_device[device] = {k: v.to(device) for k, v in self.cpu.items()}
        return self.on_device[device]

    @torch.no_grad()
    def beats(self, act: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        """
        Beat frames of each sequence, as madmom's DBNBeatTrackingProcessor returns them (in frames, not seconds).
        Input:
            act: [M, T] float32 beat activations (sigmoid outputs), on the device to decode on
            chunk: sequences decoded at once (memory: about 100 kB each at 50 fps and T = 500)
        Output:
            [M, T] bool, True at beat frames; no beats where madmom finds none (all activations 0, no path), and none
            for sequences with non-finite activations
        """
        out = torch.zeros(act.shape, dtype=torch.bool, device=act.device)
        for start in range(0, len(act), chunk):
            a = act[start:start + chunk]
            with np.errstate(divide="ignore", invalid="ignore"):    # log(0): madmom skips all-zero activations
                log_densities = self.observations.log_densities(a.float().cpu().numpy().reshape(-1))   # float64
            log_densities = torch.from_numpy(log_densities).to(act.device).view(*a.shape, 2)        # [m, T, 2]
            path, found = self.viterbi(log_densities)
            out[start:start + chunk] = self.correct(path, a) & (found & (a != 0).any(1) & a.isfinite().all(1))[:, None]
        return out

    def viterbi(self, log_densities: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        madmom's Viterbi decoding (hmm_numba._viterbi_kernel) of many sequences.
        Input:
            log_densities: [m, T, 2] float64, log density of each frame for non-beat (0) and beat (1) states
        Output:
            path: [m, T] long, the best state of each frame
            found: [m] bool, False where every path has probability 0 (madmom returns no path)
        """
        g = self.tensors(log_densities.device)
        m, frames, _ = log_densities.shape
        first, last, log_tempo = g["first"], g["last"], g["log_tempo"]
        v = g["init"].expand(m, -1)                                      # [m, S] best log probability of each state
        back = torch.empty(frames, m, len(first), dtype=torch.uint8, device=v.device)   # best interval before a beat
        for t in range(frames):
            d = log_densities[:, t, g["density_index"]]                 # [m, S] log density of each state
            # madmom adds (previous + log transition) + density for every candidate, then keeps the first best
            candidates = (v[:, last, None] + log_tempo) + d[:, None, first]  # [m, from, to]
            best, back[t] = candidates.max(dim=1)
            new = torch.empty_like(v)
            new[:, 1:] = v[:, :-1] + d[:, 1:]                           # inside a beat: from the previous state
            new[:, first] = best
            v = new
        best, state = v.max(dim=1)                                       # the first best final state
        path = torch.empty(m, frames, dtype=torch.long, device=v.device)
        for t in range(frames - 1, -1, -1):
            path[:, t] = state
            j = g["first_index"][state]                                  # interval of a first state, else -1
            before_beat = last[back[t].gather(1, j.clamp(min=0)[:, None]).squeeze(1).long()]
            state = torch.where(j >= 0, before_beat, state - 1)
        return path, (best > -torch.inf) & (path != 0).any(1)

    def correct(self, path: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """
        madmom's beat correction: in each run of frames whose states are in a beat range, the beat is the frame with
        the highest activation (the first of equal ones).
        Input:
            path: [m, T] long from viterbi
            act: [m, T] float32 activations
        Output:
            [m, T] bool, True at beat frames
        """
        m, frames = path.shape
        in_range = self.tensors(path.device)["beat_states"][path]       # [m, T]
        starts = in_range.clone()
        starts[:, 1:] &= ~in_range[:, :-1]
        run = (starts.cumsum(dim=1) - 1).clamp(min=0) + frames * torch.arange(m, device=path.device)[:, None]
        run, frame = run[in_range], torch.arange(frames, device=path.device).expand(m, -1)[in_range]
        peak = torch.full((m * frames,), -torch.inf, device=path.device).scatter_reduce(
            0, run, act[in_range].float(), "amax")
        at_peak = act[in_range] == peak[run]
        first_peak = torch.full((m * frames,), frames, device=path.device).scatter_reduce(
            0, run[at_peak], frame[at_peak], "amin")
        beats = torch.zeros_like(in_range)
        beats[in_range] = frame == first_peak[run]
        return beats


@lru_cache
def batched_dbn(fps: int) -> BatchedDBN:
    """One BatchedDBN per frame rate, built on first use."""
    return BatchedDBN(fps)
