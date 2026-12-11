import argparse
import itertools
import os
import tempfile
import typing
import zipfile

import matplotlib
import matplotlib.colors
import matplotlib.figure
import matplotlib.pyplot
import numpy
import pandas
import scipy.stats
import seaborn
import statannotations.Annotator
import tqdm

import notebook_pdf
import step00

cell_test_list = ["n_covered_regions", "log1p_n_covered_regions", "mean_methylation", "pct_covered_regions_chrX", "pct_covered_regions_chrY", "pct_covered_regions_chrM"]
cell_pair_list = [("log1p_n_covered_regions", "mean_methylation"), ("log1p_n_covered_regions", "pct_covered_regions_chrX"), ("log1p_n_covered_regions", "pct_covered_regions_chrY")]
region_test_list = ["n_covered_cells", "pct_covered_cells", "mean_methylation"]


def label_facet(x, color, label):
    ax = matplotlib.pyplot.gca()
    ax.text(x=0.01, y=0.85, s=f"{label} (n={len(x)})", color="black", fontsize="small", horizontalalignment="left", verticalalignment="top", transform=ax.transAxes, path_effects=step00.path_effects)


def is_small_integer(values: pandas.Series, max_range: int = 200) -> bool:
    values = values.dropna()
    return bool(numpy.allclose(a=values, b=numpy.round(a=values)) and ((values.max() - values.min()) <= max_range))


def draw_facet_histogram(data: pandas.DataFrame, test: str, individual_list: typing.List[str], palette: typing.Dict[str, str], ylabel: str) -> matplotlib.figure.Figure:
    height = max(6.0, 18.0 / len(individual_list))
    g = seaborn.FacetGrid(data=data, row=step00.sample_column, row_order=individual_list, hue=step00.sample_column, hue_order=individual_list, palette=palette, aspect=24.0 / height, height=height, sharey=False)

    if is_small_integer(values=data[test]):
        g.map(seaborn.histplot, test, stat="proportion", discrete=True, linewidth=1, edgecolor="white")
    else:
        g.map(seaborn.histplot, test, stat="proportion", bins=numpy.histogram_bin_edges(a=data[test].dropna(), bins=50), linewidth=1, edgecolor="white")

    g.map(label_facet, test)
    g.set_titles(template="")
    g.set_axis_labels(x_var="", y_var="")
    g.figure.supxlabel(t=test.replace("_", " "))
    g.figure.supylabel(t=ylabel)
    g.tight_layout()
    return g.figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("cell", help="Input cell QC TSV(.gz) file", type=str)
    parser.add_argument("region", help="Input region QC TSV(.gz) file", type=str)
    parser.add_argument("output", help="Output ZIP file", type=str)

    args = parser.parse_args()

    step00.check_suffix(filename=args.cell, suffixes={".tsv", ".tsv.gz"})
    step00.check_suffix(filename=args.region, suffixes={".tsv", ".tsv.gz"})
    step00.check_suffix(filename=args.output, suffixes={".zip"})

    notebook = notebook_pdf.Notebook(title="Draw covered regions", script=__file__, packages=("matplotlib", "numpy", "pandas", "scipy", "seaborn", "statannotations"))

    with notebook.cell(title="Read QC tables"):
        cell_data = pandas.read_csv(filepath_or_buffer=args.cell, sep="\t", index_col=0)
        print(cell_data)

        region_data = pandas.read_csv(filepath_or_buffer=args.region, sep="\t", index_col=0)
        print(region_data)

        individual_list = sorted(set(cell_data[step00.sample_column]))
        assert (individual_list == sorted(set(region_data[step00.sample_column]))), "Individuals differ between cell and region tables!!"

        palette = dict(zip(individual_list, itertools.cycle(matplotlib.colors.TABLEAU_COLORS)))
        print("Individual:", len(individual_list), palette)

        assert all(column in cell_data.columns for column in cell_test_list), "Missing cell QC columns!!"
        assert all(column in region_data.columns for column in region_test_list), "Missing region QC columns!!"
        print(cell_data.groupby(by=step00.sample_column)[cell_test_list].describe().T)
        print(region_data.groupby(by=step00.sample_column)[region_test_list].describe().T)

    with notebook.cell(title="Plot settings"):
        matplotlib.use(backend="Agg")
        matplotlib.rcParams.update(step00.matplotlib_parameters)
        seaborn.set_theme(context="poster", style="whitegrid", rc=step00.matplotlib_parameters)

    with tempfile.TemporaryDirectory() as directory:
        figure_list: typing.List[str] = list()

        with notebook.cell(title="Cell QC per individual", note="Mann-Whitney U p-values are uncorrected for multiple comparisons."):
            for cell_test in tqdm.tqdm(iterable=cell_test_list, postfix=step00.main_file()):
                fig, ax = matplotlib.pyplot.subplots(figsize=(24, 18))
                seaborn.histplot(data=cell_data, x=cell_test, hue=step00.sample_column, hue_order=individual_list, palette=palette, stat="count", bins=50, multiple="stack", linewidth=1, edgecolor="white", ax=ax)
                seaborn.move_legend(obj=ax, loc="upper right", fontsize="x-small", title_fontsize="x-small")
                matplotlib.pyplot.xlabel(xlabel=cell_test.replace("_", " "))
                matplotlib.pyplot.ylabel(ylabel="Number of cells")
                matplotlib.pyplot.tight_layout()
                step00.save_figure(fig=fig, name=f"{directory}/Cell-{cell_test}-Hist", figure_list=figure_list)

                fig, ax = matplotlib.pyplot.subplots(figsize=(18, 18))
                seaborn.violinplot(data=cell_data, x=step00.sample_column, order=individual_list, y=cell_test, hue=step00.sample_column, hue_order=individual_list, palette=palette, inner="box", cut=0, linewidth=2, legend=False, ax=ax)
                if len(individual_list) > 1:
                    statannotations.Annotator.Annotator(ax=ax, pairs=list(itertools.combinations(iterable=individual_list, r=2)), data=cell_data, x=step00.sample_column, order=individual_list, y=cell_test, hue=step00.sample_column, hue_order=individual_list).configure(test="Mann-Whitney", comparisons_correction=None, show_test_name=False, text_format="full", pvalue_format_string="{:.1e}", p_separators=False, fontsize="xx-small", loc="inside", hide_non_significant=True, verbose=0).apply_and_annotate()
                counts = cell_data[step00.sample_column].value_counts()
                ax.set_xticks(ticks=range(len(individual_list)), labels=[f"{individual}\n(n={counts[individual]})" for individual in individual_list], fontsize="x-small", rotation="vertical")
                matplotlib.pyplot.xlabel(xlabel="")
                matplotlib.pyplot.ylabel(ylabel=cell_test.replace("_", " "))
                matplotlib.pyplot.tight_layout()
                step00.save_figure(fig=fig, name=f"{directory}/Cell-{cell_test}-Violin", figure_list=figure_list)

                if len(individual_list) < 2:
                    continue

                p_data = pandas.DataFrame(data=0.0, index=individual_list, columns=individual_list)
                for individual_a in individual_list:
                    for individual_b in individual_list:
                        if individual_a == individual_b:
                            continue
                        values_a = cell_data.loc[cell_data[step00.sample_column] == individual_a, cell_test].dropna()
                        values_b = cell_data.loc[cell_data[step00.sample_column] == individual_b, cell_test].dropna()
                        p_value = scipy.stats.mannwhitneyu(x=values_a, y=values_b)[1]
                        p_data.loc[individual_a, individual_b] = 0.0 if numpy.isnan(p_value) else -numpy.log10(p_value)
                print(cell_test, "-log10(p), Mann-Whitney U, uncorrected:")
                print(p_data)

                fig, ax = matplotlib.pyplot.subplots(figsize=(18, 18))
                seaborn.heatmap(data=p_data, cmap="Reds", vmin=0, annot=True, fmt=".1f", cbar=False, square=True, xticklabels=True, yticklabels=True, ax=ax)
                matplotlib.pyplot.title(label=f"{cell_test.replace('_', ' ')}\n-log10(p), Mann-Whitney U, uncorrected", fontsize="small")
                matplotlib.pyplot.xlabel(xlabel="")
                matplotlib.pyplot.ylabel(ylabel="")
                matplotlib.pyplot.xticks(rotation="vertical", fontsize="x-small")
                matplotlib.pyplot.yticks(rotation="horizontal", fontsize="x-small")
                matplotlib.pyplot.tight_layout()
                step00.save_figure(fig=fig, name=f"{directory}/Cell-{cell_test}-Heatmap", figure_list=figure_list)

        with notebook.cell(title="Cell QC pairs"):
            for cell_test_1, cell_test_2 in tqdm.tqdm(iterable=cell_pair_list, postfix=step00.main_file()):
                g = seaborn.FacetGrid(data=cell_data, col=step00.sample_column, col_order=individual_list, hue=step00.sample_column, hue_order=individual_list, palette=palette, col_wrap=min(2, len(individual_list)), height=12, aspect=1)
                g.map(seaborn.scatterplot, cell_test_1, cell_test_2, s=80, edgecolor="white", linewidth=1)
                g.set_titles(template="{col_name}")
                g.set_axis_labels(x_var=cell_test_1.replace("_", " "), y_var=cell_test_2.replace("_", " "))
                g.tight_layout()
                step00.save_figure(fig=g.figure, name=f"{directory}/Cell-{cell_test_1}-{cell_test_2}-Scatter", figure_list=figure_list)

        with notebook.cell(title="Region QC per individual"):
            for region_test in tqdm.tqdm(iterable=region_test_list, postfix=step00.main_file()):
                step00.save_figure(fig=draw_facet_histogram(data=region_data, test=region_test, individual_list=individual_list, palette=palette, ylabel="Proportion of regions"), name=f"{directory}/Region-{region_test}-HistMultiple", figure_list=figure_list)

                fig, ax = matplotlib.pyplot.subplots(figsize=(24, 18))
                seaborn.ecdfplot(data=region_data, x=region_test, hue=step00.sample_column, hue_order=individual_list, palette=palette, linewidth=4, ax=ax)
                seaborn.move_legend(obj=ax, loc="lower right", fontsize="x-small", title_fontsize="x-small")
                matplotlib.pyplot.xlabel(xlabel=region_test.replace("_", " "))
                matplotlib.pyplot.ylabel(ylabel="Cumulative proportion of regions")
                matplotlib.pyplot.tight_layout()
                step00.save_figure(fig=fig, name=f"{directory}/Region-{region_test}-ECDF", figure_list=figure_list)

        with notebook.cell(title="Covered cells vs mean methylation per region"):
            x_edges = numpy.arange(start=region_data["n_covered_cells"].min() - 0.5, stop=region_data["n_covered_cells"].max() + 1.5, step=1.0)
            y_edges = numpy.histogram_bin_edges(a=region_data["mean_methylation"].dropna(), bins=50)
            count_max = max(numpy.histogram2d(x=data["n_covered_cells"], y=data["mean_methylation"], bins=(x_edges, y_edges))[0].max() for _, data in region_data.dropna(subset=["mean_methylation"]).groupby(by=step00.sample_column))
            print("2DHist bins:", len(x_edges) - 1, "x", len(y_edges) - 1, "/ color range: 0 -", count_max)

            g = seaborn.FacetGrid(data=region_data, col=step00.sample_column, col_order=individual_list, col_wrap=min(2, len(individual_list)), height=12, aspect=1)
            g.map_dataframe(func=seaborn.histplot, x="n_covered_cells", y="mean_methylation", bins=(x_edges, y_edges), cmap="Blues", vmin=0, vmax=count_max, cbar=True)
            g.set_titles(template="{col_name}")
            g.set_axis_labels(x_var="n covered cells", y_var="mean methylation")
            g.tight_layout()
            step00.save_figure(fig=g.figure, name=f"{directory}/Region-n_covered_cells-mean_methylation-2DHist", figure_list=figure_list)

        with notebook.cell(title="Covered regions per chromosome"):
            chromosome_data = pandas.crosstab(index=region_data["Chromosome"], columns=region_data[step00.sample_column]).reindex(columns=individual_list)
            chromosome_data = chromosome_data.loc[sorted(chromosome_data.index, key=step00.chromosome_order)]
            print(chromosome_data)

            fig, ax = matplotlib.pyplot.subplots(figsize=(6 + 4 * len(individual_list), 24))
            seaborn.heatmap(data=chromosome_data, cmap="Blues", annot=True, fmt="d", annot_kws={"fontsize": "xx-small"}, cbar=False, xticklabels=True, yticklabels=True, ax=ax)
            matplotlib.pyplot.xlabel(xlabel="")
            matplotlib.pyplot.ylabel(ylabel="")
            matplotlib.pyplot.xticks(rotation="vertical", fontsize="x-small")
            matplotlib.pyplot.yticks(rotation="horizontal", fontsize="x-small")
            matplotlib.pyplot.tight_layout()
            step00.save_figure(fig=fig, name=f"{directory}/Region-Chromosome-Heatmap", figure_list=figure_list)

        with notebook.cell(title="Save"):
            with zipfile.ZipFile(file=args.output, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zip_file:
                for figure in tqdm.tqdm(iterable=figure_list, postfix=step00.main_file()):
                    zip_file.write(filename=figure, arcname=os.path.basename(p=figure))
            print(len(figure_list), "files in", args.output)

        notebook.write_pdf(path=args.output)
