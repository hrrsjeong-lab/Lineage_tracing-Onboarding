import argparse
import itertools
import os
import tempfile
import typing
import zipfile

import anndata
import matplotlib
import matplotlib.colors
import matplotlib.patches
import matplotlib.pyplot
import numpy
import pandas
import scipy.stats
import seaborn
import statannotations.Annotator
import tqdm

import notebook_pdf
import step00

metric_list = ["accuracy", "continuity"]
pair_marker_size = 5
no_clone = "none"


def exclude_label(exclude: str) -> str:
    return "All chromosomes" if (exclude in step00.missing_values) else f"Without {exclude}"


def cell_clone_labels(clones: pandas.Series, min_clone_size: int = 2) -> typing.List[str]:
    labels = clones.astype(dtype=str)
    labels = labels.where(cond=~labels.str.contains(pat="nan", regex=False), other="nan")
    counts = labels.value_counts()
    labels = labels.where(cond=(labels == "nan") | (labels.map(arg=counts) >= min_clone_size), other="nan")
    return labels.tolist()


def strip_labels(values: pandas.Series) -> typing.List[str]:
    labels = values.astype(dtype=str)
    return labels.where(cond=~labels.isin(values=step00.missing_values), other="nan").tolist()


def spearman_label(data: pandas.DataFrame) -> str:
    if len(data) < 3:
        return f"Spearman r not computed (n={len(data)})"
    correlation, p_value = scipy.stats.spearmanr(a=data["Shared regions"], b=data["Corrected similarity"])
    if numpy.isnan(p_value):
        return f"Spearman r not computed (n={len(data)})"
    return f"Spearman r={correlation:.3f}, p={step00.pvalue_format(p_value=p_value)}"


def mantel_spearman_pvalue(matrix_a: numpy.ndarray, matrix_b: numpy.ndarray, permutations: int, seed: int) -> float:
    upper = numpy.triu_indices_from(arr=matrix_a, k=1)
    rank_a = numpy.zeros(shape=matrix_a.shape, dtype=float)
    rank_a[upper] = scipy.stats.rankdata(a=matrix_a[upper])
    rank_a = rank_a + rank_a.T
    rank_b = scipy.stats.rankdata(a=matrix_b[upper])
    observed = abs(numpy.corrcoef(x=rank_a[upper], y=rank_b)[0, 1])

    generator = numpy.random.default_rng(seed=seed)
    count = 0
    for _ in tqdm.tqdm(iterable=range(permutations), postfix=step00.main_file()):
        permutation = generator.permutation(x=matrix_a.shape[0])
        if abs(numpy.corrcoef(x=rank_a[permutation[upper[0]], permutation[upper[1]]], y=rank_b)[0, 1]) >= observed:
            count += 1
    return (count + 1) / (permutations + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input MethylTree H5AD files from run_methyltree.py", type=str, nargs="+")
    parser.add_argument("output", help="Output ZIP file", type=str)
    parser.add_argument("--permutations", help="Number of Mantel permutations", type=int, default=10 ** 4)
    parser.add_argument("--strip", help="Obs column drawn as the color strip and used for same/different pairs when there is no clone truth", type=str, default="Plate")
    parser.add_argument("--max-pairs", help="Maximum cell pairs drawn per scatter or regression plot (statistics use all pairs)", type=int, default=25000)

    args = parser.parse_args()

    step00.check_suffixes(filenames=args.input, suffixes={".h5ad", ".h5", ".hdf5"})
    step00.check_suffix(filename=args.output, suffixes={".zip"})
    assert (args.permutations > 0), "Permutations must be positive!!"
    assert (args.max_pairs > 0), "Maximum pairs must be positive!!"

    notebook = notebook_pdf.Notebook(title="Draw MethylTree", script=__file__, packages=("anndata", "matplotlib", "numpy", "pandas", "scipy", "seaborn", "statannotations", "statsmodels"))

    with notebook.cell(title="Read MethylTree results"):
        adatas: typing.List[anndata.AnnData] = list()
        clone_tables: typing.List[pandas.DataFrame] = list()

        for file in tqdm.tqdm(iterable=args.input, postfix=step00.main_file()):
            for adata in tqdm.tqdm(iterable=step00.split_methyltree(adata=anndata.read_h5ad(filename=file)), leave=False, postfix=step00.main_file()):
                adatas.append(adata)
                if "accuracy_table" not in adata.uns:
                    continue

                clone_data = adata.uns["accuracy_table"].copy()
                clone_data[step00.sample_column] = adata.uns["parameters"]["Individual"]
                clone_data["Exclude"] = exclude_label(exclude=adata.uns["parameters"]["exclude"])
                clone_tables.append(clone_data)

        if clone_tables:
            clone_data = pandas.concat(objs=clone_tables, ignore_index=True)
            clone_data["clone"] = clone_data["clone"].astype(dtype=str)
            print(clone_data)
        else:
            clone_data = pandas.DataFrame()
            print("No clone truth: accuracy figures are skipped.")

        individual_list = sorted(set(str(adata.uns["parameters"]["Individual"]) for adata in adatas))
        exclude_list = sorted(set(exclude_label(exclude=adata.uns["parameters"]["exclude"]) for adata in adatas), key=lambda x: (x != exclude_label(exclude="none"), x))
        palette = dict(zip(individual_list, itertools.cycle(matplotlib.colors.TABLEAU_COLORS)))
        print("Individual:", individual_list)
        print("Exclude:", exclude_list)

    with notebook.cell(title="Plot settings"):
        matplotlib.use(backend="Agg")
        matplotlib.rcParams.update(step00.matplotlib_parameters)
        seaborn.set_theme(context="poster", style="whitegrid", rc=step00.matplotlib_parameters)

    with tempfile.TemporaryDirectory() as directory:
        figure_list: typing.List[str] = list()
        pair_inputs: typing.List[typing.Tuple[str, str, pandas.DataFrame, numpy.ndarray, numpy.ndarray, str]] = list()

        with notebook.cell(title="Heatmaps in MethylTree leaf order", note=f"With clone truth, the strip shows clones; Unassigned: cells without a clone label or in a clone with only one cell (the rule MethylTree uses for accuracy). Without clone truth, the strip shows obs['{args.strip}'] for confounder checks; it is not a lineage truth."):
            for adata in tqdm.tqdm(iterable=adatas, postfix=step00.main_file()):
                parameters = adata.uns["parameters"]
                individual = parameters["Individual"]
                name = f"{individual}-{step00.safe_name(name=exclude_label(exclude=parameters['exclude']))}"
                order = numpy.argsort(a=adata.obs["MethylTree_order"].to_numpy())

                if parameters["clone"] != no_clone:
                    strip_title, pair_name, missing_label = "Clone", "clone", "Unassigned"
                    labels: typing.List[str] = cell_clone_labels(clones=adata.obs[parameters["clone"]].iloc[order])
                    assert (labels == cell_clone_labels(clones=pandas.Series(data=adata.uns["ordered_clone_array"]))), f"{individual}: clone labels differ from MethylTree!!"
                elif args.strip in adata.obs.columns:
                    strip_title, pair_name, missing_label = args.strip, args.strip, "Missing"
                    labels = strip_labels(values=adata.obs[args.strip].iloc[order])
                else:
                    strip_title, pair_name, missing_label = "None", "", "Missing"
                    labels = ["nan"] * adata.n_obs

                label_order = sorted(dict.fromkeys(x for x in labels if (x != "nan")))
                codes = numpy.array(object=[(0 if (x in step00.missing_values) else label_order.index(x) + 1) for x in labels])
                print(name, strip_title, len(label_order), label_order)

                local_palette = dict(zip(label_order, itertools.cycle(matplotlib.colormaps["tab20"].colors)))
                label_cmap = matplotlib.colors.ListedColormap(colors=[step00.missing_color] + [local_palette[x] for x in label_order])
                label_counts = pandas.Series(data=labels).value_counts()
                missing_count = int(label_counts.get(key="nan", default=0))
                legend_items = ([(0, f"{missing_label} (n={missing_count})")] if ((parameters["clone"] != no_clone) or (missing_count > 0)) else list()) + [(code + 1, f"{label} (n={label_counts[label]})") for code, label in enumerate(iterable=label_order)]
                legend_handles = [matplotlib.patches.Patch(facecolor=label_cmap(X=code), edgecolor="none", label=label) for code, label in legend_items]

                similarity = pandas.DataFrame(data=adata.obsm["X_similarity"][order][:, order], index=order, columns=order, dtype=numpy.float64)
                shared_sites = pandas.DataFrame(data=adata.obsm["X_shared_sites"][order][:, order], index=order, columns=order, dtype=int)
                upper = numpy.triu_indices_from(arr=shared_sites.to_numpy(), k=1)

                heatmaps = [("Similarity", similarity, "viridis", numpy.percentile(a=similarity.to_numpy().flatten(), q=40), numpy.percentile(a=numpy.triu(m=similarity.to_numpy(), k=1), q=99), "Corrected similarity"), ("SharedSites", shared_sites, "Blues", 0, numpy.percentile(a=shared_sites.to_numpy()[upper], q=99), "Shared covered regions")]
                for heatmap_name, heatmap_data, heatmap_cmap, heatmap_vmin, heatmap_vmax, colorbar_label in tqdm.tqdm(iterable=heatmaps, postfix=step00.main_file()):
                    fig, ax = matplotlib.pyplot.subplot_mosaic(mosaic=[["Legend", ".", "Horizontal_Color", "."], ["Legend", "Vertical_Color", "Heatmap", "Colorbar"]], figsize=(35, 25), width_ratios=[6, 1, 24, 1], height_ratios=[1, 24])
                    seaborn.heatmap(data=heatmap_data, vmin=heatmap_vmin, vmax=heatmap_vmax, cmap=heatmap_cmap, cbar=True, cbar_ax=ax["Colorbar"], xticklabels=False, yticklabels=False, rasterized=True, ax=ax["Heatmap"])
                    ax["Heatmap"].set_xlabel(xlabel=f"Cells (n={len(order)})")
                    ax["Vertical_Color"].set_ylabel(ylabel=f"Cells (n={len(order)})")
                    ax["Vertical_Color"].imshow(X=codes[:, numpy.newaxis], cmap=label_cmap, vmin=0, vmax=len(label_order), aspect="auto", interpolation="none", rasterized=True)
                    ax["Horizontal_Color"].imshow(X=codes[numpy.newaxis, :], cmap=label_cmap, vmin=0, vmax=len(label_order), aspect="auto", interpolation="none", rasterized=True)
                    for strip in ["Vertical_Color", "Horizontal_Color"]:
                        ax[strip].grid(visible=False)
                        ax[strip].set_xticks(ticks=[])
                        ax[strip].set_yticks(ticks=[])
                    ax["Legend"].set_axis_off()
                    ax["Legend"].legend(handles=legend_handles, title=strip_title, loc="upper left", bbox_to_anchor=(0, 1), borderaxespad=0, frameon=False)
                    ax["Colorbar"].tick_params(axis="y", labelsize="xx-small")
                    ax["Colorbar"].set_ylabel(ylabel=colorbar_label, fontsize="x-small")
                    fig.suptitle(t=f"{individual} / {exclude_label(exclude=parameters['exclude'])}\ncell n={parameters['n_cells']} / region n={parameters['n_regions']}")
                    fig.tight_layout()
                    step00.save_figure(fig=fig, name=f"{directory}/{name}-{heatmap_name}-Heatmap", figure_list=figure_list)

                same_pair = (codes[upper[0]] > 0) & (codes[upper[0]] == codes[upper[1]])
                pair_data = pandas.DataFrame(data={"Shared regions": shared_sites.to_numpy()[upper], "Corrected similarity": similarity.to_numpy()[upper], "Pair": numpy.where(same_pair, f"Same {pair_name}", f"Different {pair_name}") if pair_name else "All pairs"})
                pair_inputs.append((individual, name, pair_data, shared_sites.to_numpy(), similarity.to_numpy(), pair_name))

        with notebook.cell(title="Shared covered regions vs corrected similarity", note=f"Scatter: Spearman over all cell pairs. Regression: Spearman over same-clone (or same-{args.strip}) pairs only; n in the legend counts cell pairs. Spearman p-values treat cell pairs as independent; the Mantel p-value permutes cells over all pairs ({args.permutations} permutations). Plots draw at most {args.max_pairs} random pairs; statistics use all pairs."):
            for individual, name, pair_data, shared_matrix, similarity_matrix, pair_name in tqdm.tqdm(iterable=pair_inputs, postfix=step00.main_file()):
                pair_counts = pair_data["Pair"].value_counts()
                same_data = pair_data.loc[(pair_data["Pair"] == f"Same {pair_name}")]
                all_pairs_label = spearman_label(data=pair_data)
                same_pair_label = spearman_label(data=same_data)
                mantel_p_value = mantel_spearman_pvalue(matrix_a=shared_matrix, matrix_b=similarity_matrix, permutations=args.permutations, seed=42)
                print(name, "pairs:", pair_counts.to_dict(), "/ All pairs:", all_pairs_label, (f"/ Same {pair_name}: {same_pair_label}" if pair_name else "/ No same/different pairs"), "/ Mantel p:", step00.pvalue_format(p_value=mantel_p_value))

                drawing_data = pair_data if (len(pair_data) <= args.max_pairs) else pair_data.sample(n=args.max_pairs, random_state=42)
                print(name, "pairs drawn:", len(drawing_data), "of", len(pair_data))

                fig, ax = matplotlib.pyplot.subplots(figsize=(18, 18))
                seaborn.regplot(data=drawing_data, x="Shared regions", y="Corrected similarity", color=palette[individual], fit_reg=True, robust=True, seed=42, scatter_kws=dict(s=40, linewidth=0, rasterized=True), ax=ax)
                ax.text(x=0.5, y=0.5, s=all_pairs_label, transform=ax.transAxes, color="black", path_effects=step00.path_effects, fontsize="x-small", horizontalalignment="center", verticalalignment="center")
                matplotlib.pyplot.tight_layout()
                step00.save_figure(fig=fig, name=f"{directory}/{name}-SharedSites-Similarity-Scatter", figure_list=figure_list)

                pair_order = [f"Different {pair_name}", f"Same {pair_name}"]
                drawn_counts = drawing_data["Pair"].value_counts().reindex(index=pair_order, fill_value=0)
                if (not pair_name) or (drawn_counts.min() < 3):
                    print(name, "regression skipped: drawn pairs", drawn_counts.to_dict())
                    continue

                g = seaborn.lmplot(data=drawing_data, x="Shared regions", y="Corrected similarity", hue="Pair", hue_order=pair_order, palette={pair_order[0]: step00.missing_color, pair_order[1]: palette[individual]}, height=18, aspect=1, legend=True, facet_kws={"legend_out": False}, scatter=True, fit_reg=True, robust=True, seed=42, scatter_kws=dict(s=pair_marker_size))
                for handle in g.legend.legend_handles:
                    handle.set_sizes(sizes=[10 * pair_marker_size])
                for text in g.legend.get_texts():
                    text.set_text(s=f"{text.get_text()} (n={pair_counts.get(key=text.get_text(), default=0)})")
                g.ax.text(x=0.5, y=0.5, s=f"Same {pair_name}: {same_pair_label}", transform=g.ax.transAxes, color="black", path_effects=step00.path_effects, fontsize="x-small", horizontalalignment="center", verticalalignment="center")
                step00.save_figure(fig=g.figure, name=f"{directory}/{name}-SharedSites-Similarity-Regression", figure_list=figure_list)

        with notebook.cell(title="Observed vs Random", note="Mann-Whitney U test per individual without multiple-comparison correction. Skipped without clone truth."):
            for metric in tqdm.tqdm(iterable=(metric_list if (not clone_data.empty) else list()), postfix=step00.main_file()):
                observed_data = clone_data[[step00.sample_column, "Exclude", "clone", "clone_size", metric]].assign(Type="Observed")
                random_data = clone_data[[step00.sample_column, "Exclude", "clone", "clone_size", f"random_{metric}"]].rename(columns={f"random_{metric}": metric}).assign(Type="Random")
                long_data = pandas.concat(objs=[observed_data, random_data], ignore_index=True)
                clone_individual_list = sorted(set(clone_data[step00.sample_column]))
                clone_exclude_list = [exclude for exclude in exclude_list if (exclude in set(clone_data["Exclude"]))]

                fig, axes = matplotlib.pyplot.subplots(ncols=len(clone_exclude_list), figsize=(18 * len(clone_exclude_list), 18), sharey=True, squeeze=False)
                for ax, exclude in zip(axes.flat, clone_exclude_list):
                    drawing_data = long_data.loc[(long_data["Exclude"] == exclude)]
                    seaborn.violinplot(data=drawing_data, x=step00.sample_column, order=clone_individual_list, y=metric, hue="Type", hue_order=["Observed", "Random"], linewidth=2.5, cut=0, inner="box", legend=(ax is axes.flat[0]), ax=ax)
                    statannotations.Annotator.Annotator(ax=ax, pairs=[((individual, "Observed"), (individual, "Random")) for individual in clone_individual_list], data=drawing_data, x=step00.sample_column, order=clone_individual_list, y=metric, hue="Type", hue_order=["Observed", "Random"]).configure(test="Mann-Whitney", comparisons_correction=None, show_test_name=False, text_format="full", pvalue_format_string="{:.1e}", p_separators=False, loc="inside", verbose=1, fontsize="xx-small").apply_and_annotate()
                    counts = drawing_data.loc[(drawing_data["Type"] == "Observed")].groupby(by=step00.sample_column).size()
                    ax.set_xticks(ticks=range(len(clone_individual_list)), labels=[f"{individual}\n({counts.get(key=individual, default=0)} clones)" for individual in clone_individual_list], fontsize="x-small", rotation=90)
                    ax.set_title(label=exclude, fontsize="small")
                    ax.set_xlabel(xlabel="")
                    ax.set_ylabel(ylabel=f"Per-clone {metric}")
                matplotlib.pyplot.tight_layout()
                step00.save_figure(fig=fig, name=f"{directory}/Clone-{metric}-Violin", figure_list=figure_list)

                g = seaborn.relplot(data=clone_data, x="clone_size", y=metric, hue=step00.sample_column, hue_order=clone_individual_list, palette=palette, col="Exclude", col_order=clone_exclude_list, s=400, alpha=0.6, edgecolor="white", linewidth=1, height=18, aspect=1.0, facet_kws={"legend_out": False})
                g.set_titles(template="{col_name}")
                g.set_axis_labels(x_var="Clone size (cells)", y_var=f"Per-clone {metric}")
                g.set(ylim=(-0.05, 1.05))
                g.tight_layout()
                step00.save_figure(fig=g.figure, name=f"{directory}/Clone-size-{metric}-Scatter", figure_list=figure_list)

                if len(clone_exclude_list) < 2:
                    continue

                pair_data = clone_data.pivot_table(index=[step00.sample_column, "clone"], columns="Exclude", values=metric).dropna().reset_index()
                print(metric, clone_exclude_list[0], "vs", clone_exclude_list[1], "clones:", len(pair_data))

                g = seaborn.relplot(data=pair_data, x=clone_exclude_list[0], y=clone_exclude_list[1], hue=step00.sample_column, hue_order=clone_individual_list, palette=palette, col=step00.sample_column, col_order=clone_individual_list, col_wrap=min(2, len(clone_individual_list)), s=400, alpha=0.6, edgecolor="white", linewidth=1, height=24, aspect=1.0, legend=False)
                counts = pair_data.groupby(by=step00.sample_column).size()
                for ax, individual in zip(g.axes.flat, clone_individual_list):
                    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=2, zorder=0)
                    ax.set_title(label=f"{individual} ({counts.get(key=individual, default=0)} clones)")
                g.set_axis_labels(x_var=f"{clone_exclude_list[0]}: {metric}", y_var=f"{clone_exclude_list[1]}: {metric}")
                g.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05))
                g.tight_layout()
                step00.save_figure(fig=g.figure, name=f"{directory}/Clone-{metric}-Exclude-Scatter", figure_list=figure_list)

        with notebook.cell(title="Save"):
            with zipfile.ZipFile(file=args.output, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zip_file:
                for figure in tqdm.tqdm(iterable=figure_list, postfix=step00.main_file()):
                    zip_file.write(filename=figure, arcname=os.path.basename(p=figure))

        notebook.write_pdf(path=args.output)
