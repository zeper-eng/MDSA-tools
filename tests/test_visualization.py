# Use non-GUI backend during tests (safe on CI)
import matplotlib
matplotlib.use("Agg", force=True)
from pathlib import Path
import numpy as np
import pytest
from matplotlib.figure import Figure
import mdsa_tools.Viz as vz


def test_visualize_reduction_largebins_saves_file(tmp_path, small_embedding):
    out = tmp_path / "viz_continuous.png"
    vz.visualize_reduction(
        embedding_coordinates=small_embedding,
        color_mappings=None,      # triggers continuous colormap branch
        savepath=out,        # function expects a file path here
        title="Test Continuous",
        cmap=None,
        axis_one_label=None,
        axis_two_label=None,
        cbar_label=None,
        gridvisible=False,
    )

    assert out.exists(), "visualize_reduction did not create the output file"
    assert out.stat().st_size > 0, "output image is empty"


def test_visualize_reduction_saves_file(tmp_path, small_embedding, less_than_256_bin_colormappings):
    out = tmp_path / "viz_discrete.png"
    vz.visualize_reduction(
        embedding_coordinates=small_embedding,
        color_mappings=less_than_256_bin_colormappings,  # triggers discrete colormap branch
        savepath=out,
        title="Test Discrete",
        cmap=None,
        axis_one_label=None,
        axis_two_label=None,
        cbar_label=None,
        gridvisible=False,
    )

    assert out.exists(), "visualize_reduction did not create the output file"
    assert out.stat().st_size > 0, "output image is empty"


def test_replicatemap_from_labels_saves_png(tmp_path, simple_labels_and_frames):
    labels, frame_list = simple_labels_and_frames
    out_prefix = tmp_path / "labels"

    vz.replicatemap_from_labels(
        labels=labels,
        frame_list=frame_list,
        savepath=out_prefix,
        title="Replicate Map Test",
        xlabel="Frame",
        ylabel="Replicate",
        cmap=None,
    )

    out = tmp_path / "labels_replicate_map.png"
    assert out.is_file(), "replicatemap_from_labels did not create the output file"
    assert out.stat().st_size > 0, "output image is empty"



def test_continuous_colorbar_branch(tmp_path, small_embedding):
    out = tmp_path / "viz_auto_continuous.png"
    vz.visualize_reduction(
        embedding_coordinates=small_embedding,
        color_mappings=None,
        savepath=out,
        title=None,
        cmap=None,
        axis_one_label=None,
        axis_two_label=None,
        cbar_label=None,
        gridvisible=False,
    )

    assert out.exists()

def test_discrete_colorbar_branch(tmp_path, small_embedding,less_than_256_bin_colormappings):
    out = tmp_path / "viz_auto_discrete.png"
    vz.visualize_reduction(
        embedding_coordinates=small_embedding,
        color_mappings=less_than_256_bin_colormappings,
        savepath=out,
        title=None,
        cmap=None,
        axis_one_label=None,
        axis_two_label=None,
        cbar_label=None,
        gridvisible=False,
    )
    
    assert out.exists()

def test_plot_silhouette_scores(tmp_path,kvals_and_silscores):
    kvals,scores=kvals_and_silscores
    out_prefix = tmp_path    
    
    best_k = vz.plot_sillohette_scores(
        cluster_range=kvals,
        silhouette_scores=scores,
        outfile_path=str(out_prefix),
        title="Sil scores",
        xlabel="k",
        ylabel="score",
    )

    assert best_k==5

def test_plot_elbow_scores(tmp_path,kvals_and_inertiascores):
    k_vals, inertia_scores=kvals_and_inertiascores
    out_prefix = tmp_path / "elbow_test"  
    
    best_k = vz.plot_elbow_scores(
        cluster_range=k_vals,
        inertia_scores=inertia_scores,
        outfile_path=str(out_prefix),
        title="Elbow Test",
        xlabel="k",
        ylabel="Inertia"
    )

    # Verify the returned optimal k
    assert best_k == 5 

def test_plot_elbow_scores(tmp_path,kvals_and_inertiascores):
    k_vals, inertia_scores=kvals_and_inertiascores
    out_prefix = tmp_path / "elbow_test"  
    
    best_k = vz.plot_elbow_scores(
        cluster_range=k_vals,
        inertia_scores=inertia_scores,
        outfile_path=str(out_prefix),
        title="Elbow Test",
        xlabel="k",
        ylabel="Inertia"
    )

    # Verify the returned optimal k
    assert best_k == 5 

###############################
#Moving into MDcircos Creation#
###############################

def test_MDcircos_creation(tmp_path,rankedweights_df):
    vz.create_MDcircos_from_weightsdf(rankedweights_df,str(tmp_path))
    return

#nice to see the submodules are working as intended
def test_extract_properties_from_weightsdf(rankedweights_df):
    vz.extract_properties_from_weightsdf(rankedweights_df)
    return



import matplotlib.pyplot as plt
###############################
#colorbars and other misc#
###############################

def test_add_continuous_colorbar_runs(emptyplotting_space):
    fig, ax = emptyplotting_space
    scatter = ax.scatter([0, 1, 2], [0, 1, 2], c=[0.1, 0.2, 0.3])
    cbar = vz.add_continuous_colorbar(scatter, labels=[0.1, 0.2, 0.3], cbar_label="val", ax=ax)
    assert cbar is not None
    plt.close(fig)


def test_add_discrete_colorbar_runs(emptyplotting_space):
    fig, ax = emptyplotting_space
    labels = ["A", "B", "A"]
    scatter = ax.scatter([0, 1, 2], [0, 1, 2], c=[0, 1, 0])
    cbar = vz.add_discrete_colorbar(scatter, labels, cbar_label="cats", ax=ax)
    assert cbar is not None
    plt.close(fig)


def test_set_ticks_runs(emptyplotting_space):
    fig, ax = emptyplotting_space
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 200)
    vz.set_ticks(ax=ax)  # should adjust ticks, not error
    plt.close(fig)


def test_create_2d_color_mappings_returns_colors():
    labels = [0, 0, 1, 2]
    colors = vz.create_2d_color_mappings(labels)
    assert len(colors) == len(labels)

################################
#lineplots contours more circos#
################################
def test_rmsd_lineplots(tmp_path,rmsd_df):
    out = tmp_path / "rmsd"
    vz.rmsd_lineplots(rmsd_df, outfilepath=str(out))



def test_contour_embedding_space(tmp_path,small_embedding):
    out = tmp_path / "contour.png"
    vz.contour_embedding_space(str(out), small_embedding, levels=5)
    


def test_make_MDCircos_object_small_and_large():
    small = vz.make_MDCircos_object([1, 2, 3])
    assert small is not None
    large = vz.make_MDCircos_object(list(range(60)))
    assert large is not None


def test_get_Circos_coordinates_and_mdcircos_graph(tmp_path):
    circle = vz.make_MDCircos_object(["1", "2"])
    arc = vz.get_Circos_coordinates("1", circle)
    assert isinstance(arc, tuple)
    weights = {"1-2": 0.5}
    outprefix = str(tmp_path / "circos")
    vz.mdcircos_graph(circle, weights, savepath=outprefix)
   


###############################
#testing bubblewrap           #
###############################

def test_bubbleplots_manifold_learning(tmp_path,analyzer):
    fillerdf=analyzer.perform_optimized_UMAP_local(max_neighbors=5,min_neighbors=2,eval_n=2)
    vz.bubble_grid_manifoldlearning(fillerdf,savepath=str(tmp_path/"sweep"))
    assert (tmp_path/"sweep_umap_sweep.png").is_file()


def test_visualize_reduction_shares_colorbar_across_subplots(tmp_path, small_embedding):
    fig, axes = plt.subplots(1, 2)
    norm = matplotlib.colors.Normalize(vmin=0, vmax=1)
    unused_output = tmp_path / "subplot.png"
    try:
        for ax in axes:
            vz.visualize_reduction(
                small_embedding[:3],
                color_mappings=[0, 1, 1],
                color_palette=["blue", "orange"],
                savepath=unused_output,
                ax=ax,
                norm=norm,
                global_colorbar=True,
                global_colorbar_ticks=[0, 1],
                cbar_label="System",
            )

        assert len(fig.axes) == 3  # Two panels and one shared colorbar.
        assert all(ax.collections[0].norm is norm for ax in axes)
        assert all(ax.collections[0].cmap(0) == matplotlib.colors.to_rgba("blue") for ax in axes)
        assert fig.axes[-1].get_xlabel() == "System"
        assert list(fig.axes[-1].get_xticks()) == [0, 1]
        assert plt.fignum_exists(fig.number)
        assert not unused_output.exists()
    finally:
        plt.close(fig)


@pytest.fixture
def captured_plots(monkeypatch):
    """Inspect real Agg artists while avoiding large image writes."""
    saved = []
    initial_figure = plt.figure()

    def capture(figure, filename, **kwargs):
        figure.canvas.draw()
        saved.append((str(filename), figure, kwargs))

    monkeypatch.setattr(Figure, "savefig", capture)
    yield saved
    for _, figure, _ in saved:
        plt.close(figure)
    plt.close(initial_figure)


def test_discrete_colorbar_defaults_preserve_categories_and_colors():
    fig, ax = plt.subplots()
    try:
        scatter = ax.scatter([0, 1, 2], [0, 1, 2], c=[20, 10, 20])
        cbar = vz.add_discrete_colorbar(scatter, [20, 10, 20], ax=ax)
        fig.canvas.draw()
        assert [t.get_text() for t in cbar.ax.get_yticklabels()] == ["10", "20"]
        np.testing.assert_array_equal(scatter.get_array(), [1, 0, 1])
        np.testing.assert_allclose(scatter.norm.boundaries, [-0.5, 0.5, 1.5])
        assert scatter.cmap is matplotlib.cm.plasma_r
        assert cbar.ax.get_ylabel() == "Value"
    finally:
        plt.close(fig)


@pytest.mark.parametrize("labels,names", [
    ([20, 10, 20], {10: "Closed", 20: "Open"}),
    ([20, 10, 20], ["Closed", "Open"]),
    (["open", "closed", "open"], {"closed": "Closed", "open": "Open"}),
])
def test_discrete_colorbar_custom_ticklabels_only_change_text(labels, names):
    fig, axes = plt.subplots(1, 2)
    try:
        scatters = [ax.scatter([0, 1, 2], [0, 1, 2], c=[20, 10, 20]) for ax in axes]
        vz.add_discrete_colorbar(scatters[0], labels, ax=axes[0])
        custom = vz.add_discrete_colorbar(
            scatters[1], labels, ax=axes[1], cbar_ticklabels=names,
            cbar_fontsize=14, cbar_tick_fontsize=12, font_family="serif",
        )
        fig.canvas.draw()
        assert [t.get_text() for t in custom.ax.get_yticklabels()] == ["Closed", "Open"]
        np.testing.assert_allclose(scatters[0].get_facecolors(), scatters[1].get_facecolors())
        np.testing.assert_array_equal(scatters[0].get_array(), scatters[1].get_array())
        assert custom.ax.yaxis.label.get_fontsize() == 14
        assert custom.ax.get_yticklabels()[0].get_fontsize() == 12
        assert custom.ax.get_yticklabels()[0].get_fontfamily() == ["serif"]
    finally:
        plt.close(fig)


def test_discrete_colorbar_custom_ticklabels_follow_sparse_ticks():
    labels = np.arange(101)
    names = ["State %d" % value for value in labels]
    fig, ax = plt.subplots()
    try:
        scatter = ax.scatter(labels, labels, c=labels)
        cbar = vz.add_discrete_colorbar(scatter, labels, ax=ax, cbar_ticklabels=names)
        np.testing.assert_array_equal(cbar.get_ticks(), labels[::10])
        assert [t.get_text() for t in cbar.ax.get_yticklabels()] == names[::10]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("names", [["Only one"], {10: "Missing category"}])
def test_discrete_colorbar_rejects_incomplete_ticklabels(names):
    fig, ax = plt.subplots()
    try:
        scatter = ax.scatter([0, 1], [0, 1], c=[10, 20])
        with pytest.raises(ValueError):
            vz.add_discrete_colorbar(scatter, [10, 20], ax=ax, cbar_ticklabels=names)
    finally:
        plt.close(fig)


def test_visualize_reduction_legacy_positional_call(captured_plots):
    coordinates = np.array([[0, 0], [1, 1], [2, 0]])
    result = vz.visualize_reduction(
        coordinates, None, [20, 10, 20], "legacy.png", "Legacy", None,
        "First", "Second", "Category", False, None, 30,
    )
    filename, fig, _ = captured_plots[0]
    ax = fig.axes[0]
    scatter = ax.collections[0]
    assert result is None
    assert filename == "legacy.png"
    np.testing.assert_allclose(fig.get_size_inches(), [16, 12])
    assert scatter.cmap is matplotlib.cm.magma_r
    assert scatter.get_alpha() == 0.6
    np.testing.assert_allclose(scatter.get_sizes(), [matplotlib.rcParams["lines.markersize"] ** 2])
    assert ax.get_legend() is None
    assert [t.get_text() for t in fig.axes[1].get_yticklabels()] == ["10", "20"]
    assert not plt.fignum_exists(fig.number)


@pytest.mark.parametrize("labels,names", [
    ([20, 10, 20], {10: "Closed", 20: "Open"}),
    (["open", "closed", "open"], {"closed": "Closed", "open": "Open"}),
])
def test_visualize_reduction_legend_names_keep_category_colors(labels, names):
    fig, ax = plt.subplots()
    try:
        result = vz.visualize_reduction(
            np.array([[0, 0], [1, 1], [2, 0]]), color_mappings=labels,
            color_palette=["navy", "gold"], ax=ax, legend_labels=names,
            legendtitle="Conformation", legend_loc="upper left", legend_fontsize=11,
        )
        fig.canvas.draw()
        legend = ax.get_legend()
        assert result is None
        assert [t.get_text() for t in legend.get_texts()] == ["Closed", "Open"]
        assert legend.get_title().get_text() == "Conformation"
        assert legend.get_texts()[0].get_fontsize() == 11
        assert len(fig.axes) == 1
        scatter = ax.collections[0]
        expected = [scatter.get_facecolors()[1], scatter.get_facecolors()[0]]
        for handle, color in zip(legend.legend_handles, expected):
            np.testing.assert_allclose(
                matplotlib.colors.to_rgba(handle.get_markerfacecolor(), alpha=handle.get_alpha()), color,
            )
        assert plt.fignum_exists(fig.number)
    finally:
        plt.close(fig)


def test_visualize_reduction_optional_styles_and_ticklabels():
    fig, ax = plt.subplots()
    try:
        vz.visualize_reduction(
            np.array([[0, 0], [1, 1], [2, 0]]), color_mappings=[20, 10, 20], ax=ax,
            title="States", axis_one_label="X", axis_two_label="Y",
            title_fontsize=17, label_fontsize=13, tick_fontsize=9, font_family="serif",
            marker_size=71, marker="s", alpha=0.8, edgecolor="black", linewidth=2,
            cbar_ticklabels={10: "Closed", 20: "Open"}, xlim=(-2, 3), ylim=(-1, 4),
            facecolor="ivory",
        )
        fig.canvas.draw()
        scatter = ax.collections[0]
        np.testing.assert_allclose(scatter.get_sizes(), [71])
        np.testing.assert_allclose(scatter.get_linewidths(), [2])
        np.testing.assert_allclose(scatter.get_edgecolors()[0], [0, 0, 0, 0.8])
        assert scatter.get_alpha() == 0.8
        assert ax.title.get_fontsize() == 17
        assert ax.xaxis.label.get_fontsize() == 13
        assert ax.get_xlabel() == "X"
        assert ax.get_ylabel() == "Y"
        assert ax.get_xticklabels()[0].get_fontsize() == 9
        assert ax.title.get_fontfamily() == ["serif"]
        assert ax.get_xlim() == (-2, 3)
        assert ax.get_ylim() == (-1, 4)
        np.testing.assert_allclose(ax.get_facecolor(), matplotlib.colors.to_rgba("ivory"))
        assert [t.get_text() for t in fig.axes[1].get_yticklabels()] == ["Closed", "Open"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("labels", [[5, 20, 90], np.array([5, 20, 90], dtype=object)])
def test_visualize_reduction_legend_preserves_shared_normalization(labels):
    fig, ax = plt.subplots()
    norm = matplotlib.colors.Normalize(vmin=0, vmax=100)
    try:
        vz.visualize_reduction(
            np.array([[0, 0], [1, 1], [2, 0]]), color_mappings=labels,
            ax=ax, norm=norm, legend_labels={5: "First", 20: "Second", 90: "Third"},
        )
        fig.canvas.draw()
        scatter = ax.collections[0]
        assert scatter.norm is norm
        np.testing.assert_array_equal(scatter.get_array(), [5, 20, 90])
        for handle, color in zip(ax.get_legend().legend_handles, scatter.get_facecolors()):
            np.testing.assert_allclose(
                matplotlib.colors.to_rgba(handle.get_markerfacecolor(), alpha=handle.get_alpha()), color,
            )
    finally:
        plt.close(fig)


@pytest.mark.parametrize("coordinates", [np.empty((0, 2)), np.array([[0, 0], [1, 1]])])
def test_visualize_reduction_empty_category_array_without_colorbar(coordinates):
    fig, ax = plt.subplots()
    try:
        assert vz.visualize_reduction(coordinates, color_mappings=[], ax=ax, show_colorbar=False) is None
        assert len(ax.collections) == 1
        assert plt.fignum_exists(fig.number)
    finally:
        plt.close(fig)


def test_visualize_reduction_global_colorbar_fonts():
    fig, axes = plt.subplots(1, 2)
    norm = matplotlib.colors.Normalize(vmin=0, vmax=1)
    try:
        for ax in axes:
            vz.visualize_reduction(
                np.array([[0, 0], [1, 1]]), color_mappings=[0, 1], ax=ax,
                norm=norm, global_colorbar=True, global_colorbar_ticks=[0, 1],
                cbar_label="System", cbar_fontsize=14, cbar_tick_fontsize=9, font_family="serif",
            )
        fig.canvas.draw()
        cbar_ax = fig.axes[-1]
        assert len(fig.axes) == 3
        assert all(ax.collections[0].norm is norm for ax in axes)
        assert cbar_ax.get_xlabel() == "System"
        assert cbar_ax.xaxis.label.get_fontsize() == 14
        assert cbar_ax.get_xticklabels()[0].get_fontsize() == 9
        assert cbar_ax.get_xticklabels()[0].get_fontfamily() == ["serif"]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("kwargs", [
    {"legend_labels": {10: "Closed"}},
    {"legend_labels": {10: "Closed", 20: "Open"}, "show_legend": False},
    {"cbar_ticklabels": ["Closed", "Open"], "show_colorbar": False},
    {"cbar_ticklabels": ["Closed", "Open"], "global_colorbar": True,
     "norm": matplotlib.colors.Normalize(10, 20)},
    {"show_legend": True, "global_colorbar": True,
     "norm": matplotlib.colors.Normalize(10, 20)},
    {"show_legend": True, "cbar_type": "continous"},
])
def test_visualize_reduction_rejects_inapplicable_category_options(kwargs):
    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError):
            vz.visualize_reduction(
                np.array([[0, 0], [1, 1]]), color_mappings=[10, 20], ax=ax, **kwargs,
            )
    finally:
        plt.close(fig)


def test_replicatemap_labels_styles_and_legacy_filename(captured_plots):
    result = vz.replicatemap_from_labels(
        [20, 10, 20, 10], [2, 2], savepath="states", dpi=30,
        legend_labels={10: "Closed", 20: "Open"}, legendtitle="State",
        marker_size=8, alpha=0.75,
        figsize=(7, 3), title="Replicates", title_fontsize=15,
        xlabel="Frame", ylabel="Run", label_fontsize=12,
    )
    filename, fig, _ = captured_plots[0]
    ax = fig.axes[0]
    assert result is None
    assert filename == "states_replicate_map.png"
    np.testing.assert_allclose(fig.get_size_inches(), [7, 3])
    assert ax.yaxis_inverted()
    assert ax.title.get_fontsize() == 15
    np.testing.assert_allclose(ax.collections[0].get_sizes(), [8])
    assert ax.collections[0].get_alpha() == 0.75
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Closed", "Open"]
    assert len(fig.axes) == 1
    assert not plt.fignum_exists(fig.number)


def test_replicatemap_defaults_preserve_markers_and_colors(captured_plots):
    assert vz.replicatemap_from_labels([20, 10], [2], "legacy", dpi=30) is None
    filename, fig, _ = captured_plots[0]
    scatter = fig.axes[0].collections[0]
    assert filename == "legacy_replicate_map.png"
    assert scatter.cmap is matplotlib.cm.magma_r
    assert scatter.get_alpha() == 1
    np.testing.assert_array_equal(scatter.get_sizes(), [1])
    assert fig.axes[0].get_legend() is None


def test_replicatemap_custom_ticklabels_preserve_colors(captured_plots):
    vz.replicatemap_from_labels([20, 10], [2], "default", dpi=30)
    plt.figure()
    vz.replicatemap_from_labels(
        [20, 10], [2], "named", dpi=30, cbar_ticklabels=["Closed", "Open"],
    )
    default = captured_plots[0][1]
    named = captured_plots[1][1]
    assert [t.get_text() for t in named.axes[1].get_yticklabels()] == ["Closed", "Open"]
    np.testing.assert_allclose(
        default.axes[0].collections[0].get_facecolors(),
        named.axes[0].collections[0].get_facecolors(),
    )


def test_visualize_reduction_explicit_output_format(tmp_path):
    out = tmp_path / "embedding.svg"
    assert vz.visualize_reduction(
        np.array([[0, 0], [1, 1]]), color_mappings=[0, 1], savepath=out,
        figsize=(3, 2), dpi=30, file_format="svg",
    ) is None
    assert "<svg" in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("plotter,scores,suffix", [
    (vz.plot_sillohette_scores, [0.1, 0.3, 0.5, 0.8, 0.7], "sillohuette_plot"),
    (vz.plot_elbow_scores, [500, 320, 220, 180, 170], "elbow_plot"),
])
def test_cluster_score_optional_styles_keep_best_k(plotter, scores, suffix, captured_plots):
    best_k = plotter(
        np.array([2, 3, 4, 5, 6]), np.array(scores), outfile_path="scores_", dpi=30,
        figsize=(5, 3), marker_size=9, marker="s", alpha=0.7, linewidth=3,
        linestyle=":", title_fontsize=16, label_fontsize=12, tick_fontsize=9,
        font_family="serif", show_legend=False, xlim=(1, 7), ylim=(0, 600),
        facecolor="ivory", gridvisible=False, file_format="svg",
    )
    filename, fig, kwargs = captured_plots[0]
    ax = fig.axes[0]
    line = ax.lines[0]
    assert best_k == 5
    assert filename == "scores_" + suffix + ".svg"
    assert kwargs["format"] == "svg"
    np.testing.assert_allclose(fig.get_size_inches(), [5, 3])
    assert line.get_markersize() == 9
    assert line.get_marker() == "s"
    assert line.get_alpha() == 0.7
    assert line.get_linewidth() == 3
    assert line.get_linestyle() == ":"
    assert ax.title.get_fontsize() == 16
    assert ax.xaxis.label.get_fontsize() == 12
    assert ax.get_xticklabels()[0].get_fontsize() == 9
    assert ax.title.get_fontfamily() == ["serif"]
    assert ax.get_legend() is None
    assert ax.get_xlim() == (1, 7)
    assert ax.get_ylim() == (0, 600)
    assert not any(line.get_visible() for line in ax.get_xgridlines())
    np.testing.assert_allclose(ax.get_facecolor(), matplotlib.colors.to_rgba("ivory"))


@pytest.mark.parametrize("groups,names", [
    ([10, 10, 20, 20], {10: "First", 20: "Second"}),
    (["closed", "closed", "open", "open"], {"closed": "First", "open": "Second"}),
    ([True, True, False, False], {False: "First", True: "Second"}),
    ([2.0, 2.0, 4.0, 4.0], {2.0: "First", 4.0: "Second"}),
])
def test_rmsd_legend_labels_keep_hue_colors(groups, names, captured_plots):
    import pandas as pd

    data = pd.DataFrame({"window": [1, 2, 1, 2], "rmsd": [0.5, 0.6, 0.7, 0.8], "cluster": groups})
    result = vz.rmsd_lineplots(
        data, outfilepath="states", legend_labels=names, figsize=(5, 3),
        legend_loc="upper right", legend_fontsize=11, linewidth=3, linestyle="--",
        alpha=0.7, file_format="svg", dpi=30,
    )
    filename, fig, _ = captured_plots[0]
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert result is None
    assert filename == "states_rmsdlineplot.svg"
    assert [text.get_text() for text in legend.get_texts()] == ["First", "Second"]
    assert legend.get_texts()[0].get_fontsize() == 11
    for handle, line in zip(legend.legend_handles, ax.lines[:2]):
        np.testing.assert_allclose(matplotlib.colors.to_rgba(handle.get_color()),
                                   matplotlib.colors.to_rgba(line.get_color()))
        assert line.get_linewidth() == 3
        assert line.get_alpha() == 0.7
        assert line.get_linestyle() == "--"


@pytest.mark.parametrize("kwargs", [
    {"legend_labels": ["First", "Second"]},
    {"legend_labels": {10: "First", 20: "Second"}, "show_legend": False},
])
def test_rmsd_rejects_invalid_legend_labels(kwargs, rmsd_df):
    with pytest.raises(ValueError, match="legend_labels"):
        vz.rmsd_lineplots(rmsd_df, **kwargs)


@pytest.mark.parametrize("score_column", ["pearson_r", "trustworthiness score"])
def test_bubble_grid_style_and_colorbar_suppression(score_column, captured_plots):
    import pandas as pd

    data = pd.DataFrame({
        "n_neighbors": [5, 10, 5], "min_dist": [0.1, 0.1, 0.2],
        "bubble_size": [10, 20, 30], score_column: [0.2, 0.3, 0.4],
    })
    assert vz.bubble_grid_manifoldlearning(
        data, savepath="sweep.svg", dpi=30, figsize=(5, 3), marker_size=27,
        alpha=0.8, linewidth=2, show_colorbar=False, title_fontsize=15,
        xlim=(0, 15), ylim=(0, 0.3), file_format="svg",
    ) is None
    filename, fig, _ = captured_plots[0]
    expected = "sweep.svg" if score_column == "pearson_r" else "sweep.svg_umap_sweep.svg"
    assert filename == expected
    assert len(fig.axes) == 1
    scatter = fig.axes[0].collections[0]
    np.testing.assert_allclose(scatter.get_sizes(), [27])
    np.testing.assert_allclose(scatter.get_linewidths(), [2])
    assert scatter.get_alpha() == 0.8
    assert fig.axes[0].title.get_fontsize() == 15
    assert fig.axes[0].get_xlim() == (0, 15)


def test_contour_optional_styles_and_colorbar_suppression(captured_plots):
    coordinates = np.random.default_rng(7).normal(size=(80, 2))
    assert vz.contour_embedding_space(
        "density.svg", coordinates, levels=4, dpi=30, figsize=(5, 3),
        cmap="plasma", show_colorbar=False, title="Density", title_fontsize=16,
        xlabel="First", label_fontsize=12, xlim=(-4, 4), ylim=(-3, 3), file_format="svg",
    ) is None
    filename, fig, _ = captured_plots[0]
    ax = fig.axes[0]
    assert filename == "density.svg"
    assert len(fig.axes) == 1
    np.testing.assert_allclose(fig.get_size_inches(), [5, 3])
    assert ax.title.get_fontsize() == 16
    assert ax.xaxis.label.get_fontsize() == 12
    assert ax.get_xlim() == (-4, 4)
    assert ax.get_ylim() == (-3, 3)
    assert ax.collections


def test_circos_styles_and_optional_colorbar(captured_plots):
    circle = vz.make_MDCircos_object(["1", "2", "3"], figsize=(4, 4), label_fontsize=9, facecolor="ivory")
    np.testing.assert_allclose(circle.figure.get_size_inches(), [4, 4])
    assert vz.mdcircos_graph(
        circle, {"1-2": 0.2, "2-3": 0.6}, savepath="circos", dpi=30,
        title="Contacts", title_fontsize=15, cbar_label="Weight", cbar_fontsize=12,
        cbar_tick_fontsize=9, file_format="svg",
    ) is None
    assert [entry[0] for entry in captured_plots] == ["circos.svg", "circos_colorbar.svg"]
    main, colorbar = [entry[1] for entry in captured_plots]
    assert circle.ax.title.get_fontsize() == 15
    assert circle.ax.get_title() == "Contacts"
    assert colorbar.axes[0].get_ylabel() == "Weight"
    assert colorbar.axes[0].yaxis.label.get_fontsize() == 12
    assert colorbar.axes[0].get_yticklabels()[0].get_fontsize() == 9
    second = vz.make_MDCircos_object(["1", "2"])
    vz.mdcircos_graph(second, {"1-2": 0.5}, savepath="without_bar", dpi=30, show_colorbar=False)
    assert [entry[0] for entry in captured_plots][2:] == ["without_bar.png"]


def test_create_circos_from_weights_forwards_styles(captured_plots):
    import pandas as pd

    weights = pd.DataFrame({
        "Comparisons": ["1-2", "2-3"], "PC1_magnitude": [0.2, 0.6], "PC2_magnitude": [0.4, 0.8],
    })
    assert vz.create_MDcircos_from_weightsdf(
        weights, outfilepath="weights_", dpi=30, figsize=(4, 4), show_colorbar=False,
        colormap=matplotlib.cm.plasma, facecolor="ivory", file_format="svg",
    ) is None
    assert [entry[0] for entry in captured_plots] == ["weights_PC1_magnitudeviz.svg", "weights_PC2_magnitudeviz.svg"]
    for _, fig, _ in captured_plots:
        np.testing.assert_allclose(fig.get_size_inches(), [4, 4])
        np.testing.assert_allclose(fig.get_facecolor(), matplotlib.colors.to_rgba("ivory"))
