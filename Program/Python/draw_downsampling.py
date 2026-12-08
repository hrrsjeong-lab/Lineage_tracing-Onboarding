import argparse
import itertools
import math
import os
import tempfile
import typing
import zipfile

import matplotlib
import matplotlib.colors
import matplotlib.pyplot
import numpy
import pandas
import seaborn
import tqdm

import notebook_pdf
import step00

metric_list = ["accuracy", "continuity"]
x_columns = {"median_shared_regions": "Median shared regions per cell pair", "keep_percent": "Covered regions kept per cell (%)"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input TSV(.gz) files from downsample_methyltree.py", type=str, nargs="+")
    parser.add_argument("output", help="Output ZIP file", type=str)

    args = parser.parse_args()

    step00.check_suffixes(filenames=args.input, suffixes={".tsv", ".tsv.gz"})
    step00.check_suffix(filename=args.output, suffixes={".zip"})

    notebook = notebook_pdf.Notebook(title="Draw down-sampling", script=__file__, packages=("matplotlib", "numpy", "pandas", "seaborn"))

    with notebook.cell(title="Read down-sampling results"):
        input_data = pandas.concat(objs=[pandas.read_csv(filepath_or_buffer=file, sep="\t") for file in tqdm.tqdm(iterable=args.input, postfix=step00.main_file())], ignore_index=True)
        ok_data = input_data.loc[(input_data["status"] == "ok")]
        print(input_data)

        individual_list = sorted(set(input_data[step00.sample_column]))
        keep_list = sorted(set(input_data["keep_percent"]))
        palette = dict(zip(individual_list, itertools.cycle(matplotlib.colors.TABLEAU_COLORS)))
        failed_counts = input_data.loc[(input_data["status"] != "ok")].groupby(by=step00.sample_column).size()
        print("Individual:", individual_list)
        print("Keep percents:", keep_list)
        print("Runs with zero-shared pairs:", failed_counts.to_dict())

    with notebook.cell(title="Summary per individual and keep percent", note="significant_runs counts replicates with permutation p < 0.05 for accuracy. The smallest attainable permutation p is 1 / (permutations + 1)."):
        summary_data = input_data.groupby(by=[step00.sample_column, "keep_percent"]).agg(runs=("status", "size"), ok_runs=("status", lambda x: int((x == "ok").sum())), median_shared_regions=("median_shared_regions", "median"), min_shared_regions=("min_shared_regions", "min"), accuracy=("accuracy", "mean"), null_accuracy_q95=("null_accuracy_q95", "mean"), significant_runs=("p_accuracy", lambda x: int((x < 0.05).sum())))
        print(summary_data)

    with notebook.cell(title="Plot settings"):
        matplotlib.use(backend="Agg")
        matplotlib.rcParams.update(step00.matplotlib_parameters)
        seaborn.set_theme(context="poster", style="whitegrid", rc=step00.matplotlib_parameters)

        ncols = min(2, len(individual_list))
        nrows = math.ceil(len(individual_list) / ncols)

    with tempfile.TemporaryDirectory() as directory:
        figure_list: typing.List[str] = list()

        with notebook.cell(title="Accuracy and continuity vs coverage", note="Lines connect the replicate mean (y) at the replicate median (x) of each keep percent. Dashed: null 95th percentile. Dotted: null mean. Points: replicates."):
            for (x_column, x_label), metric in tqdm.tqdm(iterable=list(itertools.product(x_columns.items(), metric_list)), postfix=step00.main_file()):
                fig, axes = matplotlib.pyplot.subplots(nrows=nrows, ncols=ncols, figsize=(14 * ncols, 12 * nrows), sharey=True, squeeze=False)
                for ax, individual in zip(axes.flat, individual_list):
                    drawing_data = ok_data.loc[(ok_data[step00.sample_column] == individual)]
                    line_data = drawing_data.groupby(by="keep_percent").agg(x=(x_column, "median"), y=(metric, "mean"), q95=(f"null_{metric}_q95", "mean"), null=(f"null_{metric}_mean", "mean")).sort_values(by="x")

                    ax.plot(line_data["x"], line_data["q95"], color="black", linestyle="--", linewidth=2, label="Null 95th percentile")
                    ax.plot(line_data["x"], line_data["null"], color="dimgray", linestyle=":", linewidth=2, label="Null mean")
                    ax.plot(line_data["x"], line_data["y"], color=palette[individual], linewidth=4, label="Observed mean")
                    ax.scatter(x=drawing_data[x_column], y=drawing_data[metric], color=palette[individual], s=200, alpha=0.6, edgecolor="white", linewidth=1, zorder=3, label="Replicate")

                    ax.set_xscale(value="log")
                    if x_column == "keep_percent":
                        ax.set_xticks(ticks=keep_list, labels=[str(keep) for keep in keep_list], fontsize="x-small", rotation=90)
                        ax.minorticks_off()
                    ax.set_ylim(bottom=-0.05, top=1.05)
                    ax.set_xlabel(xlabel=x_label, fontsize="small")
                    ax.set_ylabel(ylabel=f"Mean per-clone {metric}", fontsize="small")
                    failed = int(failed_counts.get(key=individual, default=0))
                    ax.set_title(label=f"{individual} ({failed} runs with zero-shared pairs)" if failed else individual, fontsize="small")
                    ax.legend(loc="best", fontsize="xx-small")

                for ax in list(axes.flat)[len(individual_list):]:
                    ax.set_visible(b=False)

                matplotlib.pyplot.tight_layout()
                step00.save_figure(fig=fig, name=f"{directory}/{metric}-{x_column}", figure_list=figure_list)

        with notebook.cell(title="Permutation p-value vs shared regions", note="Dashed: p = 0.05."):
            fig, axes = matplotlib.pyplot.subplots(nrows=nrows, ncols=ncols, figsize=(14 * ncols, 12 * nrows), sharey=True, squeeze=False)
            for ax, individual in zip(axes.flat, individual_list):
                drawing_data = ok_data.loc[(ok_data[step00.sample_column] == individual)]
                ax.scatter(x=drawing_data["median_shared_regions"], y=-numpy.log10(drawing_data["p_accuracy"]), color=palette[individual], s=200, alpha=0.6, edgecolor="white", linewidth=1, zorder=3)
                ax.axhline(y=-numpy.log10(0.05), color="black", linestyle="--", linewidth=2)
                ax.set_xscale(value="log")
                ax.set_xlabel(xlabel=x_columns["median_shared_regions"], fontsize="small")
                ax.set_ylabel(ylabel="-log10(permutation p), accuracy", fontsize="small")
                ax.set_title(label=individual, fontsize="small")

            for ax in list(axes.flat)[len(individual_list):]:
                ax.set_visible(b=False)

            matplotlib.pyplot.tight_layout()
            step00.save_figure(fig=fig, name=f"{directory}/pvalue-median_shared_regions", figure_list=figure_list)

        with notebook.cell(title="Save"):
            with zipfile.ZipFile(file=args.output, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zip_file:
                for figure in tqdm.tqdm(iterable=figure_list, postfix=step00.main_file()):
                    zip_file.write(filename=figure, arcname=os.path.basename(p=figure))

        notebook.write_pdf(path=args.output)
