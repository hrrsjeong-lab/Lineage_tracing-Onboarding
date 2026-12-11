import argparse
import functools
import glob
import multiprocessing
import os
import re
import typing

import anndata
import numpy
import pandas
import tqdm

import notebook_pdf
import step00

allc_columns = ["chromosome", "position", "strand", "context", "mc", "cov", "methylated"]
chromosome_list = [f"chr{number}" for number in range(1, 23)] + ["chrX", "chrY", "chrM"]
key_base = 10 ** 9
cell_pattern = r"^(?P<Run>\d+)-(?P<Project>[^_]+_\d+)_(?P<Plate>Plate-\d+)-(?P<Well>Z\d+)-(?P<Barcode>[ACGTN]+)_(?P<Index8>[ACGTN]+)$"


def cell_name(filename: str) -> str:
    return re.sub(pattern=r"\.allc\..*$", repl="", string=os.path.basename(p=filename))


def read_cell(filename: str, window: int, min_calls: int) -> typing.Tuple[str, numpy.ndarray, numpy.ndarray, int, int]:
    data = pandas.read_csv(filepath_or_buffer=filename, sep="\t", header=None, names=allc_columns, usecols=["chromosome", "position", "context", "mc", "cov"], dtype={"chromosome": str, "position": numpy.int64, "context": str, "mc": numpy.int64, "cov": numpy.int64})
    codes = pandas.Categorical(values=data["chromosome"], categories=chromosome_list).codes
    keep = (codes >= 0) & data["context"].str.startswith(pat="CG").to_numpy()

    keys = codes[keep].astype(dtype=numpy.int64) * key_base + (data["position"].to_numpy()[keep] - 1) // window
    window_keys, inverse = numpy.unique(ar=keys, return_inverse=True)
    mc = numpy.bincount(inverse, weights=data["mc"].to_numpy()[keep], minlength=len(window_keys))
    cov = numpy.bincount(inverse, weights=data["cov"].to_numpy()[keep], minlength=len(window_keys))

    covered = cov >= min_calls
    values = (100.0 * mc[covered] / cov[covered]).astype(dtype=numpy.float32)
    return cell_name(filename=filename), window_keys[covered], values, int(cov.sum()), int(covered.sum())


def window_names(keys: numpy.ndarray, window: int) -> pandas.DataFrame:
    chromosomes = numpy.asarray(a=chromosome_list)[keys // key_base]
    starts = (keys % key_base) * window
    names = [f"{chromosome}_{start}_{start + window}" for chromosome, start in zip(chromosomes, starts)]
    return pandas.DataFrame(data={"Chromosome": chromosomes, "Start": starts, "End": starts + window}, index=names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input directories with per-cell ALLC files (one directory per individual)", type=str, nargs="+")
    parser.add_argument("output", help="Output H5AD file", type=str)
    parser.add_argument("--names", help="Individual (mouse) names in the same order as input", type=str, nargs="+", required=True)
    parser.add_argument("--window", help="Window size (bp)", type=int, default=500)
    parser.add_argument("--min-calls", help="Minimum CpG calls (sum of cov) for a window to be covered in a cell", type=int, default=1)
    parser.add_argument("--min-fraction", help="Keep windows covered in at least this fraction of cells, per individual", type=float, default=0.1)
    parser.add_argument("--join", help="Windows across individuals: outer keeps windows kept in any individual, inner keeps only windows kept in every individual", choices=["outer", "inner"], default="outer")
    parser.add_argument("--max-gib", help="Stop before building X if it would exceed this size (GiB); Step 02 holds about three copies of X", type=float, default=30.0)
    parser.add_argument("--cpus", help="Number of CPUs", type=int, default=1)

    args = parser.parse_args()

    step00.check_suffix(filename=args.output, suffixes={".h5ad", ".h5", ".hdf5"})
    step00.check_cpus(cpus=args.cpus)
    assert (len(args.input) == len(args.names)), f"{len(args.input)} inputs vs {len(args.names)} names!!"
    assert (len(set(args.names)) == len(args.names)), f"Duplicated names: {args.names}!!"
    assert (args.window > 0), "Window must be positive!!"
    assert (args.min_calls > 0), "Minimum calls must be positive!!"
    assert (0.0 <= args.min_fraction <= 1.0), "Minimum fraction must be in [0, 1]!!"

    notebook = notebook_pdf.Notebook(title="Import ALLC", script=__file__, packages=("anndata", "numpy", "pandas"))

    with notebook.cell(title="List ALLC files"):
        files: typing.Dict[str, typing.List[str]] = dict()
        for directory, name in zip(args.input, args.names):
            files[name] = sorted(glob.glob(pathname=f"{directory}/*.allc.*.tsv.gz"))
            assert files[name], f"{name}: no ALLC file in {directory}!!"
            print(name, len(files[name]), "cells:", directory)
        print("Window:", args.window, "bp / Minimum calls:", args.min_calls, "/ Minimum fraction:", args.min_fraction, "/ Join:", args.join, "/ CPUs:", args.cpus)

    with notebook.cell(title="Read ALLC per individual", note="A window is covered in a cell if its CpG calls (sum of cov) reach --min-calls; its value is 100 * sum(mc) / sum(cov). Windows are kept per individual if covered in at least --min-fraction of that individual's cells. With --join outer, a window kept in another individual stays NaN in this one; with --join inner, only windows kept in every individual enter X."):
        reader = functools.partial(read_cell, window=args.window, min_calls=args.min_calls)
        obs_rows: typing.List[typing.Dict[str, typing.Any]] = list()
        cell_keys: typing.List[numpy.ndarray] = list()
        cell_values: typing.List[numpy.ndarray] = list()
        kept_keys: typing.Dict[str, numpy.ndarray] = dict()

        for name in tqdm.tqdm(iterable=args.names, postfix=step00.main_file()):
            with multiprocessing.Pool(processes=args.cpus) as pool:
                results = list(tqdm.tqdm(iterable=pool.imap(func=reader, iterable=files[name], chunksize=4), total=len(files[name]), leave=False, postfix=step00.main_file()))

            observed_keys, observed_cells = numpy.unique(ar=numpy.concatenate([keys for _, keys, _, _, _ in results]), return_counts=True)
            kept_keys[name] = observed_keys[observed_cells >= (args.min_fraction * len(results))]
            print(name, "cells:", len(results), "/ observed windows:", len(observed_keys), "/ kept windows:", len(kept_keys[name]))

            for cell, keys, values, calls, windows in results:
                mask = numpy.isin(element=keys, test_elements=kept_keys[name], assume_unique=True)
                cell_keys.append(keys[mask])
                cell_values.append(values[mask])
                obs_rows.append({"Cell": cell, step00.sample_column: name, "n_cpg_calls": calls, "n_observed_windows": windows, "n_kept_windows": int(mask.sum())})
            del results

    with notebook.cell(title="Check size"):
        if args.join == "outer":
            selected_keys = numpy.unique(ar=numpy.concatenate(list(kept_keys.values())))
        else:
            selected_keys = functools.reduce(lambda a, b: numpy.intersect1d(ar1=a, ar2=b, assume_unique=True), kept_keys.values())
        shared = pandas.DataFrame(data={a: {b: len(numpy.intersect1d(ar1=kept_keys[a], ar2=kept_keys[b], assume_unique=True)) for b in args.names} for a in args.names})
        print("Kept windows shared between individuals:")
        print(shared)
        size_gib = len(obs_rows) * len(selected_keys) * numpy.dtype(dtype=numpy.float32).itemsize / 1024 ** 3
        print(f"Join: {args.join} / Expected X: {len(obs_rows)} x {len(selected_keys)} float32, {size_gib:.2f} GiB")
        assert (size_gib <= args.max_gib), f"X needs {size_gib:.2f} GiB > --max-gib {args.max_gib}!!"

    with notebook.cell(title="Build AnnData"):
        matrix = numpy.full(shape=(len(obs_rows), len(selected_keys)), fill_value=numpy.nan, dtype=numpy.float32)
        for row, (keys, values) in enumerate(iterable=zip(cell_keys, cell_values)):
            mask = numpy.isin(element=keys, test_elements=selected_keys, assume_unique=True)
            matrix[row, numpy.searchsorted(a=selected_keys, v=keys[mask])] = values[mask]

        obs_data = pandas.DataFrame(data=obs_rows).set_index(keys="Cell")
        assert (not obs_data.index.duplicated().any()), "Duplicated cells!!"
        cell_data = obs_data.index.to_series().str.extract(pat=cell_pattern)
        print("Cells with unparsed names:", int(cell_data.isna().any(axis=1).sum()))
        obs_data = pandas.concat(objs=[obs_data, cell_data], axis=1)
        print(pandas.crosstab(index=obs_data["Plate"], columns=obs_data[step00.sample_column]))
        print("Index8 found in more than one individual:", int((obs_data.groupby(by="Index8")[step00.sample_column].nunique() > 1).sum()))

        output_data = anndata.AnnData(X=matrix, obs=obs_data, var=window_names(keys=selected_keys, window=args.window))
        output_data.uns["import_allc"] = {"window": args.window, "min_calls": args.min_calls, "min_fraction": args.min_fraction, "join": args.join, "names": list(args.names)}
        print(output_data)
        print(f"Covered fraction: {(~numpy.isnan(matrix)).mean():.4f}")
        print("Value range:", float(numpy.nanmin(matrix)), float(numpy.nanmax(matrix)))

    with notebook.cell(title="Save"):
        output_data.write_h5ad(filename=args.output, **step00.anndata_compressions)

    notebook.write_pdf(path=args.output)
