import argparse
import functools
import itertools
import multiprocessing
import os
import sys
import tempfile
import typing
import zipfile

import matplotlib
import matplotlib.colors
import matplotlib.pyplot
import numpy
import pandas
import pyarrow.parquet
import scipy.cluster.hierarchy
import scipy.spatial.distance
import seaborn
import tqdm

import notebook_pdf
import step00

read_columns = ["Sample", "Chromosome", "Start", "Beta", "Depth"]
dictionary_columns = ["Sample", "Chromosome"]
key_columns = ["Sample", "Chromosome", "Window"]
bytes_per_pair = 64


def aggregate_row_groups(row_groups: typing.List[int], path: str, window: int) -> pandas.DataFrame:
    parquet_file = pyarrow.parquet.ParquetFile(source=path, read_dictionary=dictionary_columns)
    output_list = list()
    for row_group in row_groups:
        input_data = parquet_file.read_row_group(i=row_group, columns=read_columns, use_threads=False).to_pandas()
        weight = input_data["Depth"].fillna(value=1).astype(dtype=numpy.float64)
        input_data = pandas.DataFrame(data={"Sample": input_data["Sample"], "Chromosome": input_data["Chromosome"], "Window": (input_data["Start"] // window) * window, "Beta": input_data["Beta"], "Methylated": input_data["Beta"] * weight, "Weight": weight})
        output_list.append(input_data.groupby(by=key_columns, observed=True, sort=False).agg(Methylated=("Methylated", "sum"), Weight=("Weight", "sum"), Maximum=("Beta", "max")).reset_index().astype(dtype={"Sample": str, "Chromosome": str}))
    return pandas.concat(objs=output_list, ignore_index=True)


def correlation_linkage(data: pandas.DataFrame) -> numpy.ndarray:
    values = data.to_numpy(dtype=numpy.float64)
    observed = ~numpy.isnan(values)
    means = numpy.nansum(a=values, axis=1) / numpy.maximum(observed.sum(axis=1), 1)
    centered = numpy.where(observed, values - means[:, numpy.newaxis], 0.0)
    dot = centered @ centered.T
    norm = (centered * centered) @ observed.T.astype(dtype=numpy.float64)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        similarity = dot / numpy.sqrt(norm * norm.T)
    distance = numpy.clip(a=1.0 - numpy.nan_to_num(x=similarity, nan=0.0), a_min=0.0, a_max=2.0)
    numpy.fill_diagonal(a=distance, val=0.0)
    return scipy.cluster.hierarchy.linkage(y=scipy.spatial.distance.squareform(X=distance, checks=False), method="average")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input Parquet file from Step 05", type=str)
    parser.add_argument("output", help="Output ZIP file", type=str)
    parser.add_argument("--window", help="Window size (bp) of the beta matrix", type=int, default=10 ** 6)
    parser.add_argument("--min-fraction", help="Keep windows observed in at least this fraction of cells", type=float, default=0.1)
    parser.add_argument("--max-gib", help="Stop if the window table or the beta matrix would exceed this size (GiB)", type=float, default=30.0)
    parser.add_argument("--statistic", help="Value of a cell in a window: mean (Depth-weighted mean Beta) or max (largest Beta)", type=str, choices=["mean", "max"], default="mean")
    parser.add_argument("--fill-value", help="Value for a cell-window pair without any row (use nan to keep it missing)", type=float, default=numpy.nan)
    parser.add_argument("--min-windows", help="Skip the clustered heatmap of a chromosome with fewer kept windows than this (1 window: correlation undefined; 2 windows: only -1, 0 or +1)", type=int, default=3)
    parser.add_argument("--cpus", help="Number of CPUs", type=int, default=1)

    args = parser.parse_args()

    step00.check_suffix(filename=args.input, suffixes={".parquet"})
    step00.check_suffix(filename=args.output, suffixes={".zip"})
    step00.check_cpus(cpus=args.cpus)
    assert (args.window > 0) and (0.0 <= args.min_fraction <= 1.0) and (args.max_gib > 0) and (args.min_windows >= 1), "Invalid --window, --min-fraction, --max-gib or --min-windows!!"

    notebook = notebook_pdf.Notebook(title="Draw methylation", script=__file__, packages=("pandas", "pyarrow"))

    with notebook.cell(title="Aggregate Parquet file by window", note=f"One row per CpG (Mice, Test) or per covered region (Darlin) in each cell. The file is never loaded as a whole. Row groups (one cell each in Step 05 outputs) are read one at a time by {args.cpus} processes and reduced to one row per (Sample, Chromosome, {args.window} bp window) with sum(Beta x Depth), sum(Depth) and max(Beta); rows without Depth (Darlin) get weight 1. Partial rows of a cell split over row groups are then added up, so the result does not depend on the row-group layout. Memory scales with cell-window pairs, not with CpG rows."):
        parquet_file = pyarrow.parquet.ParquetFile(source=args.input)
        assert set(read_columns) <= set(parquet_file.schema_arrow.names), "Sample, Chromosome, Start, Beta and Depth are needed!!"
        assert (parquet_file.metadata.num_row_groups > 0), "No row group!!"
        print("Rows:", parquet_file.metadata.num_rows, "/ Row groups (cells):", parquet_file.metadata.num_row_groups, "/ CPUs:", args.cpus)

        chunks = [chunk.tolist() for chunk in numpy.array_split(ary=numpy.arange(start=0, stop=parquet_file.metadata.num_row_groups), indices_or_sections=min(parquet_file.metadata.num_row_groups, args.cpus * 20))]
        output_list: typing.List[pandas.DataFrame] = list()
        n_pairs = 0
        with multiprocessing.Pool(processes=args.cpus) as pool:
            for output_data in tqdm.tqdm(iterable=pool.imap(func=functools.partial(aggregate_row_groups, path=args.input, window=args.window), iterable=chunks), total=len(chunks), postfix=step00.main_file()):
                output_list.append(output_data)
                n_pairs += len(output_data)
                assert (n_pairs * bytes_per_pair / 1024 ** 3 <= args.max_gib), f"Window table passed {n_pairs} cell-window pairs (~{n_pairs * bytes_per_pair / 1024 ** 3:.1f} GiB > --max-gib {args.max_gib}); widen --window!!"

        window_data = pandas.concat(objs=output_list, ignore_index=True)
        del output_list
        cell_list = window_data["Sample"].drop_duplicates().tolist()
        window_data = window_data.astype(dtype={"Sample": "category", "Chromosome": "category"}).groupby(by=key_columns, observed=True, sort=False).agg(Methylated=("Methylated", "sum"), Weight=("Weight", "sum"), Maximum=("Maximum", "max")).reset_index()
        print("Cell-window pairs:", len(window_data), "/ Memory (GiB):", round(number=window_data.memory_usage(deep=True).sum() / 1024 ** 3, ndigits=3))
        print(window_data)

    with notebook.cell(title="Row colors and chromosomes", note="The strip beside each heatmap colors a cell by its name up to the last '-'; a name without '-' loses only its last character. Colors come in order from matplotlib XKCD_COLORS (949 colors) and repeat after that."):
        sample_list = sorted(set(map(lambda x: x[:x.rfind("-")], cell_list)))
        sample_palette = dict(zip(sample_list, itertools.cycle(matplotlib.colors.XKCD_COLORS)))
        print("Sample", len(sample_list))

        chromosome_list = sorted(window_data["Chromosome"].cat.categories.astype(dtype=str))
        print("Chromosome", len(chromosome_list), chromosome_list)
    with notebook.cell(title="Beta matrix of windows", note=f"Rows are cells (file order) and columns are {args.window} bp windows as a MultiIndex of (Chromosome, Start, End) tuples (0-based, half-open, as in Step 01). A row of the Parquet file goes to the window that holds its Start. Statistic '{args.statistic}': mean is sum(Beta x Depth) / sum(Depth) over the rows of the cell in the window, which equals sum(mc) / sum(cov) for ALLC-based files (rows without Depth, as in Darlin, get weight 1); max is the largest Beta among those rows. Windows observed in fewer than {args.min_fraction} of the cells are dropped. A cell-window pair without any row is set to {args.fill_value}. Values are float32."):
        key_base = 10 ** 9
        window_beta = (window_data["Maximum"] if (args.statistic == "max") else (window_data["Methylated"] / window_data["Weight"])).to_numpy()

        window_chromosomes = window_data["Chromosome"].cat.categories.astype(dtype=str).tolist()
        window_keys = window_data["Chromosome"].cat.codes.to_numpy().astype(dtype=numpy.int64) * key_base + window_data["Window"].to_numpy().astype(dtype=numpy.int64)
        unique_keys, cell_counts = numpy.unique(ar=window_keys, return_counts=True)
        kept_keys = sorted(unique_keys[cell_counts >= (args.min_fraction * len(cell_list))].tolist(), key=lambda value: (step00.chromosome_order(chromosome=window_chromosomes[value // key_base]), value % key_base))
        window_tuples = [(window_chromosomes[key // key_base], key % key_base, key % key_base + args.window) for key in kept_keys]
        size_gib = len(cell_list) * len(kept_keys) * numpy.dtype(dtype=numpy.float32).itemsize / 1024 ** 3
        print("Cells per observed window:", pandas.Series(data=cell_counts).describe(percentiles=[0.5, 0.9, 0.99, 0.999]).round(decimals=1).to_dict())
        assert kept_keys, f"No {args.window} bp window is observed in at least {args.min_fraction} of {len(cell_list)} cells (>= {args.min_fraction * len(cell_list):g} cells); the most observed window has {cell_counts.max(initial=0)} cells. Lower --min-fraction or widen --window!!"
        print("Cells:", len(cell_list), "/ Observed windows:", len(unique_keys), "/ Kept windows:", len(kept_keys), f"/ Matrix: {size_gib:.3f} GiB")
        assert (size_gib <= args.max_gib), f"Beta matrix needs {size_gib:.2f} GiB > --max-gib {args.max_gib}!!"

        row_codes = pandas.Index(data=cell_list).get_indexer(target=window_data["Sample"].cat.categories.astype(dtype=str))[window_data["Sample"].cat.codes.to_numpy()]
        column_codes = pandas.Index(data=kept_keys).get_indexer(target=window_keys)
        selected = (column_codes >= 0)
        matrix = numpy.full(shape=(len(cell_list), len(kept_keys)), fill_value=args.fill_value, dtype=numpy.float32)
        matrix[row_codes[selected], column_codes[selected]] = window_beta[selected]

        beta_data = pandas.DataFrame(data=matrix, index=pandas.Index(data=cell_list, name="Sample"), columns=pandas.MultiIndex.from_tuples(tuples=window_tuples, names=["Chromosome", "Start", "End"]))
        print("Statistic:", args.statistic, "/ Fill value:", args.fill_value, f"/ Observed fraction: {selected.sum() / matrix.size:.4f}")
        print(beta_data)

    with notebook.cell(title="Plot settings", note="scipy draws a dendrogram by recursion, one call per tree level. With many tied distances the tree can be almost as deep as the number of cells, so the recursion limit is raised above that number."):
        matplotlib.use(backend="Agg")
        matplotlib.rcParams.update(step00.matplotlib_parameters)
        seaborn.set_theme(context="poster", style="whitegrid", rc=step00.matplotlib_parameters)
        sys.setrecursionlimit(max(sys.getrecursionlimit(), len(beta_data) + 1000))

    with tempfile.TemporaryDirectory() as directory:
        figure_list: typing.List[str] = list()

        with notebook.cell(title="Clustered heatmaps per chromosome", note=f"One figure per chromosome with at least {args.min_windows} kept windows (with 1 window r is undefined for every pair and with 2 windows r can only be -1, 0 or +1). Columns are the kept windows in genomic order. Rows are ordered by UPGMA (average linkage) on 1 - r, where r is the correlation over the windows observed in both cells after each cell is centered by the mean of its own observed windows (as in MethylTree correlation_fast); a pair without a shared window gets r = 0. Tied distances, common when cells share few windows, make the order inside those ties arbitrary. Color scale 0 to 1 (vmin and vmax are fixed, so robust has no effect). {step00.missing_color}: no row of the cell in the window. The strip shows the row-color group of each cell."):
            for chromosome in tqdm.tqdm(iterable=beta_data.columns.get_level_values(level="Chromosome").unique(), postfix=step00.main_file()):
                drawing_data = beta_data.loc[:, chromosome]
                print(chromosome, "/ Windows:", drawing_data.shape[1])
                if drawing_data.shape[1] < args.min_windows:
                    print("Skip", chromosome, f"(fewer than --min-windows {args.min_windows})")
                    continue

                g = seaborn.clustermap(data=drawing_data, figsize=(32, 18), row_linkage=correlation_linkage(data=drawing_data), row_colors=[sample_palette[sample[:sample.rfind("-")]] for sample in drawing_data.index], row_cluster=True, col_cluster=False, vmin=0.0, vmax=1.0, cmap="Reds", robust=True, xticklabels=False, yticklabels=False, dendrogram_ratio=(0.2, 0.01))
                g.ax_heatmap.set_facecolor(color=step00.missing_color)

                step00.save_figure(fig=g.figure, name=f"{directory}/{chromosome}-dendrogram", figure_list=figure_list)
        with notebook.cell(title="Sorted heatmaps per chromosome", note=f"Same matrix, colors and strip as above without clustering. Rows are sorted by their values in the windows from left to right (ascending): the first window decides and later windows only break ties, including ties among cells missing the earlier windows. A missing value sorts after all values of its window. {step00.missing_color}: no row of the cell in the window."):
            for chromosome in tqdm.tqdm(iterable=beta_data.columns.get_level_values(level="Chromosome").unique(), postfix=step00.main_file()):
                drawing_data = beta_data.loc[:, chromosome]
                drawing_data = drawing_data.sort_values(by=list(drawing_data.columns), axis="index")

                g = seaborn.clustermap(data=drawing_data, figsize=(32, 18), row_colors=[sample_palette[sample[:sample.rfind("-")]] for sample in drawing_data.index], row_cluster=False, col_cluster=False, vmin=0.0, vmax=1.0, cmap="Reds", robust=True, xticklabels=False, yticklabels=False, dendrogram_ratio=(0.2, 0.01))
                g.ax_heatmap.set_facecolor(color=step00.missing_color)

                step00.save_figure(fig=g.figure, name=f"{directory}/{chromosome}-sort", figure_list=figure_list)
        with notebook.cell(title="Save"):
            with zipfile.ZipFile(file=args.output, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zip_file:
                for figure in tqdm.tqdm(iterable=figure_list, postfix=step00.main_file()):
                    zip_file.write(filename=figure, arcname=os.path.basename(p=figure))

        notebook.write_pdf(path=args.output)
