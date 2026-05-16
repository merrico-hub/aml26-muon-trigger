"""
simple_hit_dataset.py

A self-contained, minimal PyTorch Dataset for the L0 muon trigger structured
array base data.

Workflow
--------
1. Point the dataset at a raw_dir containing ds_N and bg_ds_N subdirs.
2. Specify which hit fields and label fields you want.
3. The dataset processes the raw structured arrays once and caches the result
   under processed_dir.  Subsequent instantiations load from the cache.
4. Load signal and background separately, then mix at whatever ratio you want
   using torch.utils.data.ConcatDataset or WeightedRandomSampler.
5. Pass directly to a standard DataLoader.

See README.md for more details.

Cache layout
------------
processed_dir/{config_hash}/{prefix}/
  hits.npy          (N_events, max_hits, F)  float32   — padded hit features
  hit_labels.npy    (N_events, max_hits)     int8      — 1=muon, -1=bg, 0=pad
  labels.npy        (N_events, L)            float32   — event-level labels
  event_index.npy   (N_events,)  structured:
                        event_id   int64   dense 0..N-1
                        event_i    int64   original file-local event_i
                        subevent_i int64
                        is_signal  bool    True for ds, False for bg_ds
                        n_hits     int64   valid hits after filter (<=max_hits)
  metadata.json     field names, config, source subdatasets
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import awkward as ak
import numpy as np
import torch
from torch.utils.data import Dataset


# ── Derived hit fields ───────────────────────────────────────────────────────
# Fields listed here can be requested in hit_fields as if they were native
# columns of the structured array.  Each entry maps a field name to a callable
# that takes the flat hit structured array and returns a float32 numpy array.
#
# To add a new derived field, simply add an entry here:
#   DERIVED_FIELDS["my_field"] = lambda h: <expression using h["..."]>
#
# Example:
#   DERIVED_FIELDS["g_r"] = lambda h: np.sqrt(h["g_x"]**2 + h["g_y"]**2).astype(np.float32)

# Nominal super-layer radii in metres, indexed by s_layer_i (0-3).
# Source: LAYER_R_LIST_4L from the project physics constants.
_SUPER_LAYER_R = np.array([4.949, 6.854, 7.527, 9.901], dtype=np.float32)

DERIVED_FIELDS: Dict[str, Callable] = {
    "g_r": lambda h: _SUPER_LAYER_R[h["s_layer_i"].astype(np.int32)],
}

# ── Structured dtype for the event index ──────────────────────────────────────

_EVENT_INDEX_DTYPE = np.dtype([
    ('event_id',    '<i8'),   # dense 0-based index assigned at processing time
    ('event_i',     '<i8'),   # original event_i from the base arrays
    ('subevent_i',  '<i8'),   # original subevent_i from the base arrays
    ('is_signal',   '?'),     # True for ds, False for bg_ds
    ('n_hits',      '<i8'),   # number of valid hits for this event (<=max_hits)
])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _discover_subdirs(base_dir: str, prefix: str) -> List[str]:
    """Return sorted list of {prefix}_N subdirectory paths."""
    entries = sorted(
        e for e in os.listdir(base_dir)
        if e.startswith(f"{prefix}_")
        and os.path.isdir(os.path.join(base_dir, e))
        and e[len(f"{prefix}_"):].isdigit()
    )
    if not entries:
        raise FileNotFoundError(
            f"No '{prefix}_N' subdirectories found under {base_dir}"
        )
    return [os.path.join(base_dir, e) for e in entries]


def _config_hash(
    hit_fields:     List[str],
    label_fields:   List[str],
    filter_name:    str,
    subdataset_ids: Optional[List[int]],
    max_hits:       int,
) -> str:
    """SHA-256 hash of the processing configuration for cache keying."""
    config = json.dumps({
        "hit_fields":     sorted(hit_fields),
        "label_fields":   sorted(label_fields),
        "hit_filter":     filter_name,
        "subdataset_ids": sorted(subdataset_ids) if subdataset_ids else "all",
        "max_hits":       max_hits,
    }, sort_keys=True)
    return hashlib.sha256(config.encode()).hexdigest()[:12]


# ── Main dataset class ────────────────────────────────────────────────────────

class SimpleHitDataset(Dataset):
    """
    Reads the L0 muon trigger base structured arrays, applies a hit filter,
    discards events with more than max_hits valid hits, pads the remainder
    to max_hits, and caches the result for fast re-loading.

    Each item is a tuple:
        (hits, hit_labels, labels, event_id)

    where
        hits       : (max_hits, F) float32  — padded hit feature matrix
        hit_labels : (max_hits,)   int8     — 1=muon, -1=bg, 0=padding
        labels     : (L,)          float32  — event-level labels
        event_id   : int64 scalar            — dense 0-based event index

    Parameters
    ----------
    raw_dir : str
        Directory containing ds_N and/or bg_ds_N subdirectories, each of
        which holds events.npy, hits.npy, event_indices.npy.
    processed_dir : str
        Directory where the processed cache will be written.
        A subdirectory named by a config hash is created automatically.
    prefix : str
        Which family to load.  Use "ds" for signal, "bg_ds" for background.
    hit_fields : list of str
        Hit array field names to extract as features.
        The order determines the feature column order.
    label_fields : list of str
        Event array field names to extract as labels.
    hit_filter : callable, optional
        Function (hits_flat_structured_array) -> bool mask.
        Only hits passing the filter are kept.
        Example: ``lambda h: (h["mPhi"] == 0) & h["is_super_hit"]``
    subdataset_ids : list of int, optional
        Load only subdatasets with these integer suffixes.
        Default: load all available subdatasets.
    max_hits : int
        Maximum number of hits per event after filtering.
        Events exceeding this are discarded.  Default: 50.
    mmap : bool
        If True, memory-map the cached arrays (low RAM, higher latency).
        If False, load into RAM (recommended for training).  Default: False.
    force : bool
        If True, reprocess and overwrite any existing cache.

    Examples
    --------
    >>> sig = SimpleHitDataset(
    ...     raw_dir       = cfg["raw_data_dir"],
    ...     processed_dir = cfg["proc_data_dir"],
    ...     prefix        = "ds",
    ...     hit_fields    = ["g_eta", "g_r", "s_layer_i"],
    ...     label_fields  = ["trk_pt", "n_muons"],
    ...     hit_filter    = lambda h: (h["mPhi"] == 0) & h["is_super_hit"],
    ...     subdataset_ids = [0],
    ...     max_hits      = 50,
    ... )
    >>> hits, mask, labels, eid = sig[0]
    >>> hits.shape, mask.shape, labels.shape
    (torch.Size([50, 3]), torch.Size([50]), torch.Size([2]))
    """

    def __init__(
        self,
        raw_dir:        str,
        processed_dir:  str,
        prefix:         str,
        hit_fields:     List[str],
        label_fields:   List[str],
        hit_filter:     Optional[Callable] = None,
        subdataset_ids: Optional[List[int]] = None,
        max_hits:       int  = 50,
        mmap:           bool = False,
        force:          bool = False,
    ) -> None:
        self.raw_dir        = raw_dir
        self.processed_dir  = processed_dir
        self.prefix         = prefix
        self.hit_fields     = list(hit_fields)
        self.label_fields   = list(label_fields)
        self.hit_filter     = hit_filter
        self.subdataset_ids = subdataset_ids
        self.max_hits       = max_hits
        self.mmap           = mmap
        self._ak_hits_cache: Optional[ak.Array] = None

        filter_name = getattr(hit_filter, "__name__", "none") if hit_filter else "none"
        config_hash = _config_hash(
            hit_fields, label_fields, filter_name, subdataset_ids, max_hits
        )
        self.cache_dir = os.path.join(processed_dir, config_hash, prefix)

        if force or not self._cache_valid():
            print(f"[SimpleHitDataset] processing '{prefix}' → {self.cache_dir}")
            self._process_and_save()
        else:
            print(f"[SimpleHitDataset] loading cache from {self.cache_dir}")

        self._load_cache()

    # ── Cache management ──────────────────────────────────────────────────────

    def _cache_valid(self) -> bool:
        """Check that the cache exists and its metadata matches current config."""
        meta_path = os.path.join(self.cache_dir, "metadata.json")
        required  = ["hits.npy", "hit_labels.npy",
                     "labels.npy", "event_index.npy", "metadata.json"]
        if not all(os.path.exists(os.path.join(self.cache_dir, f)) for f in required):
            return False
        with open(meta_path) as f:
            meta = json.load(f)
        filter_name = getattr(self.hit_filter, "__name__", "none") if self.hit_filter else "none"
        return (
            meta.get("hit_fields")     == self.hit_fields
            and meta.get("label_fields")   == self.label_fields
            and meta.get("hit_filter")     == filter_name
            and meta.get("subdataset_ids") == (sorted(self.subdataset_ids)
                                                if self.subdataset_ids else "all")
            and meta.get("max_hits")       == self.max_hits
        )

    def _load_cache(self) -> None:
        mm = "r" if self.mmap else None
        self.hits        = np.load(os.path.join(self.cache_dir, "hits.npy"),        mmap_mode=mm)
        self.hit_labels  = np.load(os.path.join(self.cache_dir, "hit_labels.npy"), mmap_mode=mm)
        self.labels      = np.load(os.path.join(self.cache_dir, "labels.npy"),      mmap_mode=mm)
        self.event_index = np.load(os.path.join(self.cache_dir, "event_index.npy"))
        with open(os.path.join(self.cache_dir, "metadata.json")) as f:
            self.metadata = json.load(f)
        # convenience dicts for column access
        self.HL = self.metadata["HL"]   # hit field name → column index
        self.GL = self.metadata["GL"]   # label field name → column index

    # ── Processing ────────────────────────────────────────────────────────────

    def _process_and_save(self) -> None:
        subdirs = _discover_subdirs(self.raw_dir, self.prefix)
        if self.subdataset_ids is not None:
            subdirs = [
                d for d in subdirs
                if int(os.path.basename(d).split("_")[-1]) in self.subdataset_ids
            ]
            if not subdirs:
                raise FileNotFoundError(
                    f"None of {self.subdataset_ids} found under "
                    f"{self.raw_dir} for prefix '{self.prefix}'"
                )

        is_signal = not self.prefix.startswith("bg")

        all_hits_list:      List[np.ndarray] = []   # per-event (n_hits, F) arrays
        all_is_signal_list: List[np.ndarray] = []
        all_labels:         List[np.ndarray] = []
        all_event_i:        List[np.ndarray] = []
        all_subevent_i:     List[np.ndarray] = []

        n_discarded = 0

        for ds_dir in subdirs:
            print(f"  {os.path.basename(ds_dir)} ...", flush=True)

            ei        = np.load(os.path.join(ds_dir, "event_indices.npy"))
            events    = np.load(os.path.join(ds_dir, "events.npy"))
            hits_flat = np.load(os.path.join(ds_dir, "hits.npy"))

            # apply hit filter
            if self.hit_filter is not None:
                keep_hits = self.hit_filter(hits_flat)
            else:
                keep_hits = np.ones(len(hits_flat), dtype=bool)

            N = len(ei)
            for ev_i in range(N):
                hs = int(ei["hit_start"][ev_i])
                he = int(ei["hit_end"][ev_i])

                ev_keep  = keep_hits[hs:he]
                ev_hits  = hits_flat[hs:he][ev_keep]
                n        = len(ev_hits)

                # discard events exceeding max_hits
                if n > self.max_hits:
                    n_discarded += 1
                    continue

                if n > 0:
                    ev_is_signal = ev_hits["is_signal"]
                    cols = np.stack(
                        [
                            DERIVED_FIELDS[f](ev_hits)
                            if f in DERIVED_FIELDS
                            else ev_hits[f].astype(np.float32)
                            for f in self.hit_fields
                        ],
                        axis=1,
                    )
                else:
                    ev_is_signal = np.array([], dtype=np.int8)
                    cols = np.zeros((0, len(self.hit_fields)), dtype=np.float32)

                all_hits_list.append(cols)
                all_is_signal_list.append(ev_is_signal)
                all_labels.append(
                    np.array([events[f][ev_i] for f in self.label_fields],
                             dtype=np.float32)
                )
                all_event_i.append(int(ei["event_i"][ev_i]))
                all_subevent_i.append(int(ei["subevent_i"][ev_i]))

        print(f"  discarded {n_discarded:,} events with > {self.max_hits} hits")

        N_total      = len(all_hits_list)
        F            = len(self.hit_fields)
        L            = len(self.label_fields)
        event_i_arr  = np.array(all_event_i,   dtype=np.int64)
        sub_i_arr    = np.array(all_subevent_i, dtype=np.int64)
        labels_arr   = np.stack(all_labels,     axis=0)           # (N, L)

        # assign dense event_id by order of appearance of unique (event_i, subevent_i)
        pairs       = np.stack([event_i_arr, sub_i_arr], axis=1)
        _, inv      = np.unique(pairs, axis=0, return_inverse=True)
        # re-index by first-occurrence order
        first_seen  = {}
        dense_id    = np.empty(N_total, dtype=np.int64)
        counter     = 0
        for idx, key in enumerate(map(tuple, pairs)):
            if key not in first_seen:
                first_seen[key] = counter
                counter += 1
            dense_id[idx] = first_seen[key]

        # pad hits to (N_total, max_hits, F) and build hit_labels
        # hit_labels convention: 1 = muon hit, -1 = bg hit, 0 = padding
        hits_padded = np.zeros((N_total, self.max_hits, F), dtype=np.float32)
        hit_labels  = np.zeros((N_total, self.max_hits),    dtype=np.int8)
        n_hits_arr  = np.zeros(N_total, dtype=np.int64)
        for i, ev_hits in enumerate(all_hits_list):
            n = len(ev_hits)
            n_hits_arr[i] = n
            if n > 0:
                hits_padded[i, :n, :] = all_hits_list[i]
                if is_signal:
                    # signal dataset: assign per-hit labels from is_signal field
                    # (signal events contain both muon hits and background hits)
                    hit_labels[i, :n] = np.where(
                        all_is_signal_list[i] >= 1, np.int8(1), np.int8(-1)
                    )
                else:
                    # background dataset: all hits are background by definition
                    hit_labels[i, :n] = np.int8(-1)

        # event_index structured array
        event_index = np.empty(N_total, dtype=_EVENT_INDEX_DTYPE)
        event_index["event_id"]   = dense_id
        event_index["event_i"]    = event_i_arr
        event_index["subevent_i"] = sub_i_arr
        event_index["is_signal"]  = is_signal
        event_index["n_hits"]     = n_hits_arr

        # save
        os.makedirs(self.cache_dir, exist_ok=True)
        np.save(os.path.join(self.cache_dir, "hits.npy"),        hits_padded)
        np.save(os.path.join(self.cache_dir, "hit_labels.npy"),  hit_labels)
        np.save(os.path.join(self.cache_dir, "labels.npy"),      labels_arr)
        np.save(os.path.join(self.cache_dir, "event_index.npy"), event_index)

        filter_name = getattr(self.hit_filter, "__name__", "none") if self.hit_filter else "none"
        metadata = {
            "prefix":        self.prefix,
            "hit_fields":    self.hit_fields,
            "label_fields":  self.label_fields,
            "hit_filter":    filter_name,
            "subdataset_ids": sorted(self.subdataset_ids) if self.subdataset_ids else "all",
            "max_hits":      self.max_hits,
            "n_events":      N_total,
            "n_discarded":   n_discarded,
            "is_signal":     is_signal,
            "subdatasets":   [os.path.basename(d) for d in subdirs],
            "HL": {f: i for i, f in enumerate(self.hit_fields)},
            "GL": {f: i for i, f in enumerate(self.label_fields)},
        }
        with open(os.path.join(self.cache_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"  saved {N_total:,} events, max_hits={self.max_hits}, "
              f"F={F}, L={L} → {self.cache_dir}")

    # ── Awkward property ──────────────────────────────────────────────────────

    @property
    def ak_hits(self) -> ak.Array:
        """
        Hits as a ragged awkward array of shape (N_events, var_hits, F).
        Padding is stripped using hit_labels != 0.
        Computed once on first access and cached on the instance.

        Useful for offline computations that need the variable-length structure.
        """
        if self._ak_hits_cache is None:
            n_hits = self.event_index["n_hits"].astype(np.int64)
            valid  = self.hits[self.hit_labels != 0]   # (N_valid_hits_total, F)
            # build a named-field awkward array using HL so columns are
            # accessible by field name: ak_hits[:, :, 'g_eta'] etc.
            ak_flat = ak.Array(
                {field: valid[:, col] for field, col in self.HL.items()}
            )
            self._ak_hits_cache = ak.unflatten(ak_flat, n_hits, axis=0)
        return self._ak_hits_cache

    # ── Dataset protocol ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.event_index)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor,
                                           torch.Tensor, int]:
        """
        Returns
        -------
        hits       : (max_hits, F) float32 — padded hit features
        hit_labels : (max_hits,)   int8    — 1=muon, -1=bg, 0=padding
        labels     : (L,)          float32 — event labels
        event_id   : int                    — dense 0-based event index
        """
        return (
            torch.from_numpy(np.array(self.hits[i])),
            torch.from_numpy(np.array(self.hit_labels[i])),
            torch.from_numpy(np.array(self.labels[i])),
            int(self.event_index["event_id"][i]),
        )

    # ── Convenience ───────────────────────────────────────────────────────────

    def split(
        self,
        splits: List[float],
        seed:   int = 42,
    ) -> List["torch.utils.data.Subset"]:
        """
        Randomly split into len(splits) Subset wrappers.

        Parameters
        ----------
        splits : list of float summing to 1, e.g. [0.8, 0.1, 0.1]
        seed   : RNG seed

        Prints a warning if any split deviates significantly from the
        expected signal fraction.
        """
        import math
        from torch.utils.data import Subset

        assert math.isclose(sum(splits), 1.0, rel_tol=1e-6), "splits must sum to 1"

        n   = len(self)
        idx = np.arange(n)
        np.random.default_rng(seed).shuffle(idx)
        bounds     = np.cumsum([0, *(np.array(splits) * n).astype(int)])
        bounds[-1] = n

        overall_sig_frac = self.event_index["is_signal"].mean()
        parts = []
        for i in range(len(splits)):
            sl       = idx[bounds[i]:bounds[i+1]]
            sig_frac = self.event_index["is_signal"][sl].mean()
            if abs(sig_frac - overall_sig_frac) > 0.02:
                print(f"  [warning] split {i}: signal fraction {sig_frac:.3f} "
                      f"deviates from overall {overall_sig_frac:.3f}")
            parts.append(Subset(self, sl))
        return parts

    def plot_event(
        self,
        i:     int,
        ax,
        x_var: str,
        y_var: str,
    ):
        """
        Plot the hits of event i in the (x_var, y_var) plane.
    
        Parameters
        ----------
        i     : dataset index of the event to plot
        ax    : matplotlib Axes
        x_var : hit field name for the x-axis (key in HL)
        y_var : hit field name for the y-axis (key in HL)
    
        Returns
        -------
        ax     : matplotlib Axes
        labels : torch.Tensor — event-level labels
    """
        hits, hit_labels, labels, event_id = self[i]

        real    = hit_labels != 0
        x       = hits[real, self.HL[x_var]].numpy()
        y       = hits[real, self.HL[y_var]].numpy()
        is_muon = hit_labels[real].numpy() == 1

        ax.scatter(x[~is_muon], y[~is_muon], s=15, c='tab:red',
                   label='bg hit',   zorder=2)
        ax.scatter(x[ is_muon], y[ is_muon], s=15, c='tab:blue',
                   label='muon hit', zorder=3)
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        ax.set_title(f'Evento {i}  (event_id={event_id})')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        return ax, labels

    def __repr__(self) -> str:
        return (
            f"SimpleHitDataset(prefix='{self.prefix}', "
            f"n_events={len(self):,}, "
            f"max_hits={self.max_hits}, "
            f"hit_fields={self.hit_fields}, "
            f"label_fields={self.label_fields})"
        )