"""Save/load assay_cls_agg tables as pickle or compressed NPZ (contiguous arrays)."""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Literal, Union

import numpy as np
import pandas as pd

SaveFormat = Literal["pkl", "npz", "both"]
EmbeddingDtype = Literal["float32", "float16"]

_KEY_CLS = "cls"
_KEY_DR = "dr_tokens"
_KEY_DR_MASK = "dr_valid_mask"
_META_COLS = ("Curve_class2", "Tox21_id")


def _np_emb_dtype(dtype: EmbeddingDtype) -> np.dtype:
    return np.float16 if dtype == "float16" else np.float32


def _stack_cls(df: pd.DataFrame, *, dtype: EmbeddingDtype) -> np.ndarray:
    np_dtype = _np_emb_dtype(dtype)
    return np.stack(
        [np.asarray(v, dtype=np_dtype).reshape(-1) for v in df["CLS"]],
        axis=0,
    )


def _stack_dr(df: pd.DataFrame, *, dtype: EmbeddingDtype) -> np.ndarray:
    np_dtype = _np_emb_dtype(dtype)
    return np.stack(
        [np.asarray(v, dtype=np_dtype).reshape(15, -1) for v in df["dr_tokens"]],
        axis=0,
    )


def _unicode_numpy(series: pd.Series) -> np.ndarray:
    s = series.astype(str)
    width = max(int(s.str.len().max()), 1)
    return s.to_numpy(dtype=f"U{width}")


def _meta_npz_array(df: pd.DataFrame, col: str) -> np.ndarray:
    if col == "Tox21_id":
        return _unicode_numpy(df[col])
    if col == "Curve_class2":
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    return df[col].to_numpy()


def save_assay_cls_agg(
    df: pd.DataFrame,
    path: Union[str, Path],
    *,
    fmt: SaveFormat = "pkl",
    dtype: EmbeddingDtype = "float32",
    compress: bool = True,
) -> None:
    """Write aggregated teacher table. *path* is a stem or file with ``.pkl`` / ``.npz`` suffix."""
    if "CLS" not in df.columns:
        raise ValueError(f"Missing 'CLS' column; columns: {list(df.columns)}")

    base = Path(path)
    if base.suffix in (".pkl", ".npz"):
        stem = base.with_suffix("")
    else:
        stem = base

    stem.parent.mkdir(parents=True, exist_ok=True)
    formats = ("pkl", "npz") if fmt == "both" else (fmt,)

    if "pkl" in formats:
        out_df = df
        if dtype == "float16":
            out_df = df.copy()
            out_df["CLS"] = [
                np.asarray(v, dtype=np.float16).reshape(-1) for v in df["CLS"]
            ]
            if "dr_tokens" in out_df.columns:
                out_df["dr_tokens"] = [
                    np.asarray(v, dtype=np.float16).reshape(15, -1)
                    for v in df["dr_tokens"]
                ]
        pkl_path = stem.with_suffix(".pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(out_df, f, protocol=pickle.HIGHEST_PROTOCOL)
        logging.info("Saved assay CLS aggregate (pkl): %s", pkl_path)

    if "npz" in formats:
        n = len(df)
        smiles = df["SMILES"].astype(str)
        protocols = df["Protocol_name"].astype(str)
        arrays: dict[str, np.ndarray] = {
            _KEY_CLS: _stack_cls(df, dtype=dtype),
            "SMILES": smiles.to_numpy(dtype=f"U{max(int(smiles.str.len().max()), 1)}"),
            "Protocol_name": protocols.to_numpy(
                dtype=f"U{max(int(protocols.str.len().max()), 1)}"
            ),
        }
        if "dr_tokens" in df.columns:
            arrays[_KEY_DR] = _stack_dr(df, dtype=dtype)
        if "dr_valid_mask" in df.columns:
            arrays[_KEY_DR_MASK] = np.stack(
                [np.asarray(v, dtype=bool).reshape(-1) for v in df["dr_valid_mask"]],
                axis=0,
            )
        for col in _META_COLS:
            if col in df.columns:
                arrays[col] = _meta_npz_array(df, col)

        npz_path = stem.with_suffix(".npz")
        if compress:
            np.savez_compressed(npz_path, **arrays)
        else:
            np.savez(npz_path, **arrays)
        logging.info(
            "Saved assay CLS aggregate (npz%s, %s, %s rows): %s",
            ", compressed" if compress else "",
            dtype,
            f"{n:,}",
            npz_path,
        )


def load_assay_cls_agg(path: Union[str, Path]) -> pd.DataFrame:
    """Load teacher table from ``.pkl`` or ``.npz`` (returns a DataFrame either way)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    if path.suffix == ".npz":
        return _load_npz(path)
    if path.suffix == ".pkl":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return payload if isinstance(payload, pd.DataFrame) else pd.DataFrame(payload)

    raise ValueError(f"Unsupported teacher format (use .pkl or .npz): {path}")


def _load_npz(path: Path) -> pd.DataFrame:
    try:
        return _load_npz_arrays(path, allow_pickle=False)
    except ValueError as exc:
        msg = str(exc)
        if "allow_pickle" not in msg and "Object arrays" not in msg:
            raise
        return _load_npz_arrays(path, allow_pickle=True)


def _load_npz_arrays(path: Path, *, allow_pickle: bool) -> pd.DataFrame:
    with np.load(path, allow_pickle=allow_pickle) as data:
        cls = data[_KEY_CLS]
        n = int(cls.shape[0])
        out = pd.DataFrame(
            {
                "SMILES": data["SMILES"],
                "Protocol_name": data["Protocol_name"],
                "CLS": [cls[i] for i in range(n)],
            }
        )
        if _KEY_DR in data:
            dr = data[_KEY_DR]
            out["dr_tokens"] = [dr[i] for i in range(n)]
        if _KEY_DR_MASK in data:
            mask = data[_KEY_DR_MASK]
            out["dr_valid_mask"] = [mask[i] for i in range(n)]
        for col in _META_COLS:
            if col in data:
                arr = data[col]
                out[col] = np.asarray(arr, dtype=str) if col == "Tox21_id" else arr
    return out


def estimate_npz_bytes(
    n_rows: int,
    *,
    cls_dim: int = 768,
    n_dose: int = 15,
    dtype: EmbeddingDtype = "float16",
    include_dr_tokens: bool = False,
    avg_smiles_len: int = 60,
    avg_protocol_len: int = 24,
) -> dict[str, int]:
    """Rough on-disk sizes (tensor payload + string metadata; NPZ zip overhead not modeled)."""
    bpe = 2 if dtype == "float16" else 4
    cls_bytes = n_rows * cls_dim * bpe
    dr_bytes = n_rows * n_dose * cls_dim * bpe if include_dr_tokens else 0
    meta_bytes = n_rows * (avg_smiles_len + avg_protocol_len)
    total = cls_bytes + dr_bytes + meta_bytes
    return {
        "cls": cls_bytes,
        "dr_tokens": dr_bytes,
        "metadata_strings": meta_bytes,
        "total_approx": total,
    }
