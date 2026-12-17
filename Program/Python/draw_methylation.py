import argparse
import itertools
import os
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

column_list = ["Sample", "Chromosome", "Start", "End", "Beta", "Depth"]
dictionary_columns = ["Sample", "Chromosome"]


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
    parser.add_argument("--columns", help="Columns to read (default: all)", type=str, nargs="+", choices=column_list, default=column_list)
    parser.add_argument("--window", help="Window size (bp) of the beta matrix", type=int, default=10 ** 6)
    parser.add_argument("--min-fraction", help="Keep windows observed in at least this fraction of cells", type=float, default=0.1)
    parser.add_argument("--max-gib", help="Stop before building the beta matrix if it would exceed this size (GiB)", type=float, default=30.0)
    parser.add_argument("--statistic", help="Value of a cell in a window: mean (Depth-weighted mean Beta) or max (largest Beta)", type=str, choices=["mean", "max"], default="mean")
    parser.add_argument("--fill-value", help="Value for a cell-window pair without any row (use nan to keep it missing)", type=float, default=numpy.nan)

    args = parser.parse_args()

    step00.check_suffix(filename=args.input, suffixes={".parquet"})
    step00.check_suffix(filename=args.output, suffixes={".zip"})

    notebook = notebook_pdf.Notebook(title="Draw methylation", script=__file__, packages=("pandas", "pyarrow"))

    with notebook.cell(title="Read Parquet file", note="One row per CpG (Mice, Test) or per covered region (Darlin) in each cell. Sample and Chromosome are read as categorical. Start and End are int32 and Beta is float64. Depth is int32; it becomes float64 when the file holds nulls (Darlin has no depth, so all NaN)."):
        metadata = pyarrow.parquet.ParquetFile(source=args.input).metadata
        print("Rows:", metadata.num_rows, "/ Row groups (cells):", metadata.num_row_groups, "/ Columns:", args.columns)

        input_data = pandas.read_parquet(path=args.input, columns=args.columns, read_dictionary=[column for column in dictionary_columns if (column in args.columns)])
        assert (len(input_data) == metadata.num_rows), "Row count differs from the Parquet metadata!!"
        print(input_data.dtypes)
        print("Memory (GiB):", round(number=input_data.memory_usage(deep=True).sum() / 1024 ** 3, ndigits=3))
        print(input_data)

    sample_list = sorted(set(map(lambda x: x[:x.rfind("-")], input_data[column_list[0]])))
    sample_palette = dict(zip(sample_list, itertools.cycle(matplotlib.colors.XKCD_COLORS)))
    print("Sample", len(sample_list))

    chromosome_list = sorted(set(input_data[column_list[1]]))
    print("Chromosome", len(chromosome_list), chromosome_list)

    with notebook.cell(title="Beta matrix of windows", note=f"Rows are cells (file order) and columns are {args.window} bp windows as a MultiIndex of (Chromosome, Start, End) tuples (0-based, half-open, as in Step 01). A row of the Parquet file goes to the window that holds its Start. Statistic '{args.statistic}': mean is sum(Beta x Depth) / sum(Depth) over the rows of the cell in the window, which equals sum(mc) / sum(cov) for ALLC-based files (rows without Depth, as in Darlin, get weight 1); max is the largest Beta among those rows. Windows observed in fewer than {args.min_fraction} of the cells are dropped. A cell-window pair without any row is set to {args.fill_value}. Values are float32."):
        assert {"Sample", "Chromosome", "Start", "Beta", "Depth"} <= set(input_data.columns), "Sample, Chromosome, Start, Beta and Depth are needed!!"
        assert (args.window > 0) and (0.0 <= args.min_fraction <= 1.0) and (args.max_gib > 0), "Invalid --window, --min-fraction or --max-gib!!"
        key_base = 10 ** 9

        weight = input_data["Depth"].fillna(value=1).astype(dtype=numpy.float64)
        window_data = pandas.DataFrame(data={"Sample": input_data["Sample"].astype(dtype="category"), "Chromosome": input_data["Chromosome"].astype(dtype="category"), "Window": (input_data["Start"] // args.window) * args.window, "Beta": input_data["Beta"], "Methylated": input_data["Beta"] * weight, "Weight": weight})
        window_data = window_data.groupby(by=["Sample", "Chromosome", "Window"], observed=True, sort=False).agg(Methylated=("Methylated", "sum"), Weight=("Weight", "sum"), Maximum=("Beta", "max")).reset_index()
        window_beta = (window_data["Maximum"] if (args.statistic == "max") else (window_data["Methylated"] / window_data["Weight"])).to_numpy()

        cell_list = input_data["Sample"].drop_duplicates().astype(dtype=str).tolist()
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

    with notebook.cell(title="Plot settings"):
        matplotlib.use(backend="Agg")
        matplotlib.rcParams.update(step00.matplotlib_parameters)
        seaborn.set_theme(context="poster", style="whitegrid", rc=step00.matplotlib_parameters)

    with tempfile.TemporaryDirectory() as directory:
        figure_list: typing.List[str] = list()

        for chromosome in tqdm.tqdm(iterable=beta_data.columns.get_level_values(level="Chromosome").unique(), postfix=step00.main_file()):
            drawing_data = beta_data.loc[:, chromosome]
            print(drawing_data)

            g = seaborn.clustermap(data=drawing_data, figsize=(32, 18), row_linkage=correlation_linkage(data=drawing_data), row_colors=[sample_palette[sample[:sample.rfind("-")]] for sample in drawing_data.index], row_cluster=True, col_cluster=False, vmin=0.0, vmax=1.0, cmap="Reds", robust=True, xticklabels=False, yticklabels=False, dendrogram_ratio=(0.2, 0.01))
            g.ax_heatmap.set_facecolor(color=step00.missing_color)

            step00.save_figure(fig=g.figure, name=f"{directory}/{chromosome}-dendrogram", figure_list=figure_list)
            break

        for chromosome in tqdm.tqdm(iterable=beta_data.columns.get_level_values(level="Chromosome").unique(), postfix=step00.main_file()):
            drawing_data = beta_data.loc[:, chromosome]
            drawing_data = drawing_data.sort_values(by=list(drawing_data.columns), axis="index")
            print(drawing_data)

            g = seaborn.clustermap(data=drawing_data, figsize=(32, 18), row_colors=[sample_palette[sample[:sample.rfind("-")]] for sample in drawing_data.index], row_cluster=False, col_cluster=False, vmin=0.0, vmax=1.0, cmap="Reds", robust=True, xticklabels=False, yticklabels=False, dendrogram_ratio=(0.2, 0.01))
            g.ax_heatmap.set_facecolor(color=step00.missing_color)

            step00.save_figure(fig=g.figure, name=f"{directory}/{chromosome}-sort", figure_list=figure_list)
            break

        with notebook.cell(title="Save"):
            with zipfile.ZipFile(file=args.output, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zip_file:
                for figure in tqdm.tqdm(iterable=figure_list, postfix=step00.main_file()):
                    zip_file.write(filename=figure, arcname=os.path.basename(p=figure))

        notebook.write_pdf(path=args.output)
