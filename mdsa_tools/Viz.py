'''
The Visualization module stores all of the different operations for the various graphs we create.

It is not a larger object but a series of complimentary functions including helpers that make different color bars
depending on values etc.

Colorbar behavior depends on the plotting function; see each function for the
supported labels and colorbar options.



See Also
--------
mdsa_tools.Analysis : A lot of the results you will probably visualize

mdsa_tools.Data_gen_hbond.TrajectoryProcessor.create_system_representations : Build residue–residue H-bond adjacency matrices.


'''

import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pycircos.pycircos as py
import seaborn as sns
from matplotlib.colors import BoundaryNorm
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
import pandas as pd


# Miscellaneous tools
def add_continuous_colorbar(scatter, labels, cbar_label=None, ax=None, cmap=None,
                            extend="neither", format=None, dpi=600,
                            cbar_fontsize=None, cbar_tick_fontsize=None, font_family=None):
    """
    Add a continuous colorbar to a scatter plot.

    Works for numeric labels directly; for non-numeric labels, maps unique
    values to an ordinal numeric sequence and normalizes over that range.

    Parameters
    ----------
    scatter : matplotlib.collections.PathCollection
        The scatter object returned by `Axes.scatter(...)`.

    labels : array-like or None
        Values to color by. If None, uses an index-based gradient.

    cbar_label : str or None, default=None
        Colorbar label.

    ax : matplotlib.axes.Axes or None, default=None
        Target axes. Defaults to `plt.gca()`.

    cmap : str or matplotlib.colors.Colormap or None, default=None
        Colormap name or object. Defaults to `cm.inferno`.

    extend : {'neither', 'both', 'min', 'max'}, default='neither'
        Colorbar extension behavior.

    format : str or matplotlib.ticker.Formatter or None, default=None
        Formatting for colorbar tick labels.

    dpi : int, default=600
        Unused in this helper (kept for API consistency with plotting functions).

    cbar_fontsize : float or None, optional, default=None
        Colorbar label size in points. None retains 10 points.

    cbar_tick_fontsize : float or None, optional, default=None
        Colorbar tick label size in points. None retains the Matplotlib default.

    font_family : str or None, optional, default=None
        Font family for colorbar labels and ticks. None retains the default.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        The created colorbar.

    Notes
    -----
    This function also applies the computed `Normalize` and `Colormap` to the
    provided scatter so the colorbar reflects the actual plotted data.
    """
    if ax is None:
        ax = plt.gca()

    cmap_obj = plt.get_cmap(cmap or cm.inferno)

    # Build numeric values
    if labels is None:
        n = scatter.get_offsets().shape[0]
        vals = np.arange(n, dtype=float)
    else:
        vals = np.asarray(labels)

    if not np.issubdtype(vals.dtype, np.number):
        _, inv = np.unique(vals, return_inverse=True)
        vals = inv.astype(float)

    finite = np.isfinite(vals)
    if not finite.any():
        vmin, vmax = 0.0, 1.0
    else:
        vmin = float(np.nanmin(vals[finite]))
        vmax = float(np.nanmax(vals[finite]))
        if vmin == vmax:
            pad = 0.5 if vmin == 0 else 0.01 * abs(vmin)
            vmin, vmax = vmin - pad, vmax + pad

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # Ensure scatter uses this norm/cmap/data
    scatter.set_norm(norm)
    scatter.set_cmap(cmap_obj)
    scatter.set_array(vals)

    mappable = ScalarMappable(norm=norm, cmap=cmap_obj)
    mappable.set_array(vals)
    cbar = plt.colorbar(mappable, ax=ax, extend=extend, format=format)
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=10 if cbar_fontsize is None else cbar_fontsize)
    if cbar_tick_fontsize is not None:
        cbar.ax.tick_params(labelsize=cbar_tick_fontsize)
    if font_family is not None:
        for text in [cbar.ax.yaxis.label, *cbar.ax.get_yticklabels()]:
            text.set_fontfamily(font_family)
    return cbar

def add_discrete_colorbar(scatter, labels, cbar_label=None, ax=None, cmap=None, dpi=600,
                          cbar_ticklabels=None, cbar_fontsize=None, cbar_tick_fontsize=None, font_family=None):
    """
    Add a discrete (categorical) colorbar to a scatter plot.

    Maps the unique `labels` to integer IDs and shows a tick per category.
    For large cardinality (N > 100) it sparsifies ticks every 10 to improve readability.

    Parameters
    ----------
    scatter : matplotlib.collections.PathCollection
        The scatter object returned by `Axes.scatter(...)`.

    labels : array-like
        Categorical labels per point. Converted to strings for tick labels.

    cbar_label : str or None, default=None
        Colorbar label. If None, uses 'Value'.

    ax : matplotlib.axes.Axes or None, default=None
        Target axes. Defaults to `plt.gca()`.

    cmap : str or matplotlib.colors.Colormap or None, default=None
        Colormap name or object. Defaults to `cm.plasma_r`.

    dpi : int, default=600
        Unused in this helper (kept for API consistency with plotting functions).

    cbar_ticklabels : dict, sequence of str or None, optional, default=None
        Display names keyed by every original category, or in sorted unique
        category order. None displays the original values. Does not change colors.

    cbar_fontsize : float or None, optional, default=None
        Colorbar label size in points. None retains 10 points.

    cbar_tick_fontsize : float or None, optional, default=None
        Colorbar tick label size in points. None retains the Matplotlib default.

    font_family : str or None, optional, default=None
        Font family for colorbar labels and ticks. None retains the default.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        The created colorbar.

    Notes
    -----
    Sets the scatter's `norm` to a `BoundaryNorm` over integer bins matching
    the number of unique categories so colors align with discrete tick marks.
    """
    cmap=plt.get_cmap(cmap if cmap is not None else cm.plasma_r)
    if ax is None:
        ax = plt.gca()

    labels = np.asarray(labels)
    uniques, label_ids = np.unique(labels, return_inverse=True)
    N = len(uniques)
    tick_labels = [str(u) for u in uniques]
    if cbar_ticklabels is not None:
        if isinstance(cbar_ticklabels, dict):
            if any(u not in cbar_ticklabels for u in uniques):
                raise ValueError("cbar_ticklabels must include every category.")
            tick_labels = [str(cbar_ticklabels[u]) for u in uniques]
        else:
            if isinstance(cbar_ticklabels, str) or len(cbar_ticklabels) != N:
                raise ValueError("cbar_ticklabels must match the number of categories.")
            tick_labels = list(cbar_ticklabels)

    bounds = np.arange(-0.5, N + 0.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)

    scatter.set_cmap(cmap)
    scatter.set_array(label_ids)
    scatter.set_norm(norm)

    cbar = plt.colorbar(scatter, ax=ax, boundaries=bounds,
                        ticks=np.arange(N), pad=0.02, shrink=0.8)
    cbar.set_label(cbar_label or 'Value', fontsize=10 if cbar_fontsize is None else cbar_fontsize)

    if N > 100:
        tick_positions = np.arange(N)[::10]
        tick_labels = tick_labels[::10]
        cbar.set_ticks(tick_positions)

    cbar.set_ticklabels(tick_labels)
    if cbar_tick_fontsize is not None:
        cbar.ax.tick_params(labelsize=cbar_tick_fontsize)
    if font_family is not None:
        for text in [cbar.ax.yaxis.label, *cbar.ax.get_yticklabels()]:
            text.set_fontfamily(font_family)
    return cbar

def set_ticks(ax=None, dpi=600):
    """
    Set x and y ticks for an axis depending on range.

    If the axis span exceeds 100 units, ticks are placed every 10 units;
    otherwise, the existing tick locator is preserved.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None, default=None
        Axis to apply tick settings. Defaults to the current axis.

    dpi : int, default=600
        Unused in this helper (kept for API consistency with plotting functions).

    Returns
    -------
    None
        Modifies the axis in place.
    """
    if ax is None:
        ax = plt.gca()

    xmin, xmax = ax.get_xlim()
    if xmax - xmin > 100:
        ax.set_xticks(np.arange(np.floor(xmin), np.ceil(xmax) + 1, 10))

    ymin, ymax = ax.get_ylim()
    if ymax - ymin > 100:
        ax.set_yticks(np.arange(np.floor(ymin), np.ceil(ymax) + 1, 10))
    return

def _as_colormap(seq_or_cmap, categorical=True):
        if isinstance(seq_or_cmap, mcolors.Colormap):
            return seq_or_cmap
        # treat lists/tuples/arrays of colors as a user palette
        seq = list(seq_or_cmap)
        return (mcolors.ListedColormap(seq)
                if categorical
                else mcolors.LinearSegmentedColormap.from_list('custom_palette', seq))

# Replicate maps
def replicatemap_from_labels(labels, frame_list,
                             savepath=None,
                             title=None,
                             xlabel=None, ylabel=None,
                             cbar_label=None,
                             cmap=None,
                             dpi=600, figsize=None, title_fontsize=None,
                             label_fontsize=None, tick_fontsize=None, font_family=None,
                             marker_size=None, marker=None, alpha=None, edgecolor=None,
                             linewidth=None, legend_labels=None, legendtitle=None,
                             legend_loc=None, legend_fontsize=None, show_legend=None,
                             show_colorbar=None, cbar_ticklabels=None, cbar_fontsize=None,
                             cbar_tick_fontsize=None, gridvisible=None, xlim=None,
                             ylim=None, facecolor=None, file_format=None) -> None:
    """
    Plot a "replicate × frame" map of discrete labels and save to disk.

    Parameters
    ----------
    labels : array-like of shape (n_total_frames,)
        Numeric or string label per frame (e.g., k-means cluster),
        concatenated across replicates in the same order as `frame_list`.

    frame_list : array-like of shape (n_replicates,)
        Number of frames in each replicate, in the exact concatenation order
        used to build `labels`.

    savepath : str or None, default=None
        Path *prefix* where the plot is saved. If None, uses
        `os.getcwd()`. By default, the file name appended is ``'_replicate_map.png'``
        (i.e., saved at ``f"{savepath}_replicate_map.png"``).

    title : str or None, default=None
        Figure title; if None, a default is used.

    xlabel, ylabel : str or None, default=None
        Axis labels. If omitted, axes are left unlabeled.

    cbar_label : str or None, default=None
        Label for the colorbar.

    cmap : matplotlib.colors.Colormap or None, default=None
        Colormap for the label values. Defaults to ``cm.magma_r``.

    dpi : int, default=600
        Dots-per-inch used when saving the figure.

    figsize : tuple of float or None, optional, default=None
        Figure width and height in inches. None retains the current figure size.

    title_fontsize, label_fontsize : float or None, optional, default=None
        Title and axis label sizes in points. None retains existing sizes.

    tick_fontsize : float or None, optional, default=None
        Axis tick label size in points. None retains the Matplotlib default.

    font_family : str or None, optional, default=None
        Font family for title, axis labels, ticks, legend and colorbar.
        None retains existing fonts. Existing text weights and styles are retained.

    marker_size : float or array-like or None, optional, default=None
        Marker area in points squared. None retains 1.

    marker : str or matplotlib.markers.MarkerStyle or None, optional, default=None
        Scatter marker style. None retains square markers.

    alpha : float or None, optional, default=None
        Marker opacity from 0 to 1. None retains 1.

    edgecolor : color or array-like or None, optional, default=None
        Marker edge color. None retains the Matplotlib default.

    linewidth : float or array-like or None, optional, default=None
        Marker edge width in points. None retains the Matplotlib default.

    legend_labels : dict or None, optional, default=None
        Display names keyed by every original category. Enables the legend
        unless show_legend is False, which is an invalid combination.

    legendtitle : str or None, optional, default=None
        Categorical legend title. None leaves it untitled.

    legend_loc : str, int or tuple or None, optional, default=None
        Matplotlib legend location. None uses 'best'.

    legend_fontsize : float or None, optional, default=None
        Legend text size in points. None retains the Matplotlib default.

    show_legend : bool or None, optional, default=None
        Show a categorical legend instead of the colorbar. None enables it
        only when legend_labels is supplied. Uses the discrete color mapping.

    show_colorbar : bool or None, optional, default=None
        Show the colorbar when no legend is requested. None retains True.

    cbar_ticklabels : dict, sequence of str or None, optional, default=None
        Discrete colorbar names keyed by every category or in sorted unique
        category order. Requires a visible discrete colorbar.

    cbar_fontsize, cbar_tick_fontsize : float or None, optional, default=None
        Colorbar label and tick sizes in points. None retains existing sizes.

    gridvisible : bool or None, optional, default=None
        Background grid visibility. None retains False.

    xlim, ylim : tuple of float or None, optional, default=None
        Axis limits. None retains automatic limits and the inverted y-axis.

    facecolor : color or None, optional, default=None
        Figure and axes background color. None retains existing colors.

    file_format : str or None, optional, default=None
        Output format and filename extension, e.g. 'svg'. None retains PNG.

    Returns
    -------
    None
        The figure is saved to disk and closed. Nothing is returned.

    Notes
    -----
    - Uses a small square marker per (replicate, frame) and a discrete colorbar;
      switches to a continuous colorbar when there are >= 1000 unique values
      across replicate indices, frame positions, and labels.
    - Replicate index is placed on the y-axis (top row is replicate 0) and the
      axis is inverted for a top-down visual.

    Examples
    --------
    >>> labels = [0]*100 + [1]*120 + [2]*90
    >>> frames = [100, 120, 90]
    >>> replicatemap_from_labels(labels, frames, savepath="/tmp/")
    """
    cmap = cmap if cmap is not None else cm.magma_r
    savepath = savepath if savepath is not None else os.getcwd()
    show_legend = legend_labels is not None if show_legend is None else show_legend
    show_colorbar = True if show_colorbar is None else show_colorbar
    if legend_labels is not None and (not isinstance(legend_labels, dict) or not show_legend):
        raise ValueError("legend_labels requires a dictionary and a visible legend.")
    if cbar_ticklabels is not None and (show_legend or not show_colorbar):
        raise ValueError("cbar_ticklabels requires a visible discrete colorbar.")
    categories, category_ids = np.unique(labels, return_inverse=True)
    if legend_labels is not None and any(u not in legend_labels for u in categories):
        raise ValueError("legend_labels must include every category.")
    original_labels = labels
    if any(isinstance(u, (str, bytes)) for u in categories):
        labels = category_ids
    if figsize is not None:
        plt.gcf().set_size_inches(figsize)

    iterator = 0
    final_coordinates = []

    for i in range(len(frame_list)):
        current_frame_length = frame_list[i]
        current_replicate_coordinates = np.full(shape=(current_frame_length,), fill_value=i)
        frame_positions = np.arange(current_frame_length)
        frame_values = labels[iterator:iterator + current_frame_length]
        replicate_block = np.stack([current_replicate_coordinates, frame_positions, frame_values], axis=1)
        final_coordinates.append(replicate_block)
        iterator += current_frame_length

    final_coordinates = np.vstack(final_coordinates)

    y_spacing_factor = 1
    x_spacing_factor = 1

    scatter = plt.scatter(
        x=final_coordinates[:, 1] * x_spacing_factor,
        y=final_coordinates[:, 0] * y_spacing_factor,
        c=final_coordinates[:, 2],
        s=1 if marker_size is None else marker_size,
        marker='s' if marker is None else marker,
        cmap=cmap,
        alpha=1 if alpha is None else alpha,
        edgecolors=edgecolor, linewidths=linewidth)

    # Choose colorbar style
    if show_legend:
        scatter.set_array(category_ids)
        scatter.set_cmap(plt.get_cmap(cmap))
        scatter.set_norm(BoundaryNorm(np.arange(-0.5, len(categories) + 0.5), scatter.cmap.N))
        handles = [plt.Line2D([], [], linestyle='', marker='s' if marker is None else marker,
                   color=scatter.cmap(scatter.norm(i)), alpha=scatter.get_alpha(),
                   label=str(u if legend_labels is None else legend_labels[u]))
                   for i, u in enumerate(categories)]
        plt.legend(handles=handles, title=legendtitle,
                   loc='best' if legend_loc is None else legend_loc, fontsize=legend_fontsize)
    elif np.unique(final_coordinates).shape[0] >= 1000:
        if cbar_ticklabels is not None:
            raise ValueError("cbar_ticklabels requires a discrete colorbar.")
        if show_colorbar:
            add_continuous_colorbar(scatter, final_coordinates[:, 2], cbar_label, plt.gca(), cmap=cmap, dpi=dpi,
                                    cbar_fontsize=cbar_fontsize, cbar_tick_fontsize=cbar_tick_fontsize, font_family=font_family)
    elif show_colorbar:
        add_discrete_colorbar(scatter, original_labels, cbar_label, plt.gca(), cmap=cmap, dpi=dpi,
                              cbar_ticklabels=cbar_ticklabels, cbar_fontsize=cbar_fontsize,
                              cbar_tick_fontsize=cbar_tick_fontsize, font_family=font_family)

    # Style
    plt.grid(visible=False if gridvisible is None else gridvisible)
    currentaax = plt.gca()
    for spine in currentaax.spines.values():
        spine.set_visible(False)

    ax = plt.gca()
    ax.invert_yaxis()
    ax.set_title('Clusters per frame', fontsize=20, weight='bold', family='monospace', style='italic')

    if title:
        plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    if title_fontsize is not None:
        ax.title.set_fontsize(title_fontsize)
    if label_fontsize is not None:
        ax.xaxis.label.set_fontsize(label_fontsize)
        ax.yaxis.label.set_fontsize(label_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(labelsize=tick_fontsize)
    if font_family is not None:
        texts = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
        if ax.get_legend() is not None:
            texts += [ax.get_legend().get_title(), *ax.get_legend().get_texts()]
        for text in texts:
            text.set_fontfamily(font_family)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if facecolor is not None:
        ax.set_facecolor(facecolor)
        ax.figure.set_facecolor(facecolor)

    plt.tight_layout()
    plt.savefig(f'{savepath}_replicate_map.' + ('png' if file_format is None else file_format), dpi=dpi, format=file_format)
    plt.close()
    return

# K-means Cross-validation metrics
def plot_sillohette_scores(cluster_range, silhouette_scores, outfile_path=None,
                           title=None, xlabel=None, ylabel=None, dpi=600,
                           figsize=None, title_fontsize=None, label_fontsize=None,
                           tick_fontsize=None, font_family=None, marker_size=None,
                           marker=None, alpha=None, linewidth=None, linestyle=None,
                           show_legend=None, legend_loc=None, legend_fontsize=None,
                           xlim=None, ylim=None, facecolor=None, gridvisible=None,
                           file_format=None):
    """
    Plot silhouette scores over k, mark the maximum, and save.

    Parameters
    ----------
    cluster_range : array-like
        Candidate k values.

    silhouette_scores : array-like
        Silhouette score per k (same length/order as `cluster_range`).

    outfile_path : str or None, default=None
        Path prefix to save the figure. If None, uses `os.getcwd()`.
        The code appends ``'sillohuette_plot'`` (note spelling) to this string.

    title, xlabel, ylabel : str or None
        Optional figure/axis labels.

    dpi : int, default=600
        Dots-per-inch used when saving the figure.

    figsize : tuple of float or None, optional, default=None
        Figure size in inches; None keeps (8, 5).
    title_fontsize, label_fontsize, tick_fontsize : float or None, optional, default=None
        Title, axis-label, and tick sizes; None keeps the existing sizes.
    font_family : str or None, optional, default=None
        Font family for title, axis labels, ticks, and legend.
    marker_size : float or None, optional, default=None
        Score marker size in points; None uses the Matplotlib default.
    marker : str or None, optional, default=None
        Score marker style; None keeps 'o'.
    alpha : float or None, optional, default=None
        Score line opacity; None uses the Matplotlib default.
    linewidth : float or None, optional, default=None
        Score line width in points; None uses the Matplotlib default.
    linestyle : str or None, optional, default=None
        Score line style; None keeps '-'.
    show_legend : bool or None, optional, default=None
        Whether to show the optimal-k legend; None keeps it visible.
    legend_loc : str or int or None, optional, default=None
        Legend location; None uses the Matplotlib default.
    legend_fontsize : float or None, optional, default=None
        Legend text size; None uses the Matplotlib default.
    xlim, ylim : tuple of float or None, optional, default=None
        Axis limits; None keeps automatic limits.
    facecolor : color or None, optional, default=None
        Figure and axes background; None keeps the existing backgrounds.
    gridvisible : bool or None, optional, default=None
        Whether to show the grid; None keeps it visible.
    file_format : str or None, optional, default=None
        Output format and extension, e.g. 'svg'; None keeps default saving.

    Returns
    -------
    int
        k with maximum silhouette score.

    Notes
    -----
    The filename suffix used in saving is ``'sillohuette_plot'`` for historical reasons.
    """
    outfile_path = outfile_path if outfile_path is not None else os.getcwd()

    optimal_k_sil = cluster_range[np.argmax(silhouette_scores)]
    plt.figure(figsize=figsize if figsize is not None else (8, 5))
    plt.plot(cluster_range, silhouette_scores,
             marker=marker if marker is not None else 'o', markersize=marker_size,
             linestyle=linestyle if linestyle is not None else '-',
             linewidth=linewidth, alpha=alpha)
    plt.axvline(optimal_k_sil, color='red', linestyle='--', linewidth=2, label=f'Optimal k = {optimal_k_sil}')

    plt.xlabel(xlabel if xlabel is not None else 'Number of Clusters (k)')
    plt.ylabel(ylabel if ylabel is not None else 'Silhouette Score')
    plt.title(title if title is not None else 'Silhouette Score for optimal K')
    ax = plt.gca()
    if title_fontsize is not None:
        ax.title.set_fontsize(title_fontsize)
    if label_fontsize is not None:
        ax.xaxis.label.set_fontsize(label_fontsize)
        ax.yaxis.label.set_fontsize(label_fontsize)
    if show_legend is not False:
        legend = plt.legend(loc=legend_loc, fontsize=legend_fontsize)
        if font_family is not None:
            for text in legend.get_texts():
                text.set_fontfamily(font_family)
    if tick_fontsize is not None:
        ax.tick_params(labelsize=tick_fontsize)
    if font_family is not None:
        for text in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            text.set_fontfamily(font_family)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if facecolor is not None:
        ax.figure.set_facecolor(facecolor)
        ax.set_facecolor(facecolor)
    plt.grid(True if gridvisible is None else gridvisible)
    plt.savefig(outfile_path + 'sillohuette_plot' + ('.' + file_format if file_format is not None else ''),
                dpi=dpi, format=file_format)
    plt.close()
    return optimal_k_sil

def plot_elbow_scores(cluster_range, inertia_scores, outfile_path=None,
                      title=None, xlabel=None, ylabel=None, dpi=600,
                      figsize=None, title_fontsize=None, label_fontsize=None,
                      tick_fontsize=None, font_family=None, marker_size=None,
                      marker=None, alpha=None, linewidth=None, linestyle=None,
                      show_legend=None, legend_loc=None, legend_fontsize=None,
                      xlim=None, ylim=None, facecolor=None, gridvisible=None,
                      file_format=None):
    """
    Plot inertia over k, estimate the elbow via the second derivative, and save.

    Parameters
    ----------
    cluster_range : array-like
        Candidate k values.

    inertia_scores : array-like
        KMeans inertia per k (same length/order as `cluster_range`).

    outfile_path : str or None, default=None
        Path prefix to save the figure. If None, uses `os.getcwd()`.
        The code appends ``'elbow_plot'`` to this string.

    title, xlabel, ylabel : str or None
        Optional figure/axis labels.

    dpi : int, default=600
        Dots-per-inch used when saving the figure.

    figsize : tuple of float or None, optional, default=None
        Figure size in inches; None keeps (8, 5).
    title_fontsize, label_fontsize, tick_fontsize : float or None, optional, default=None
        Title, axis-label, and tick sizes; None keeps the existing sizes.
    font_family : str or None, optional, default=None
        Font family for title, axis labels, ticks, and legend.
    marker_size : float or None, optional, default=None
        Score marker size in points; None uses the Matplotlib default.
    marker : str or None, optional, default=None
        Score marker style; None keeps 'o'.
    alpha : float or None, optional, default=None
        Score line opacity; None uses the Matplotlib default.
    linewidth : float or None, optional, default=None
        Score line width in points; None uses the Matplotlib default.
    linestyle : str or None, optional, default=None
        Score line style; None keeps '-'.
    show_legend : bool or None, optional, default=None
        Whether to show the optimal-k legend; None keeps it visible.
    legend_loc : str or int or None, optional, default=None
        Legend location; None uses the Matplotlib default.
    legend_fontsize : float or None, optional, default=None
        Legend text size; None uses the Matplotlib default.
    xlim, ylim : tuple of float or None, optional, default=None
        Axis limits; None keeps automatic limits.
    facecolor : color or None, optional, default=None
        Figure and axes background; None keeps the existing backgrounds.
    gridvisible : bool or None, optional, default=None
        Whether to show the grid; None keeps it visible.
    file_format : str or None, optional, default=None
        Output format and extension, e.g. 'svg'; None keeps default saving.

    Returns
    -------
    int
        Estimated elbow k (argmin of the second difference + 1).
    """
    outfile_path=outfile_path if outfile_path is not None else os.getcwd()
    diff = np.diff(inertia_scores)
    diff2 = np.diff(diff)
    optimal_k = cluster_range[np.argmin(diff2) + 1]

    plt.figure(figsize=figsize if figsize is not None else (8, 5))
    plt.plot(cluster_range, inertia_scores,
             marker=marker if marker is not None else 'o', markersize=marker_size,
             linestyle=linestyle if linestyle is not None else '-',
             linewidth=linewidth, alpha=alpha)
    plt.axvline(optimal_k, color='red', linestyle='--', linewidth=2, label=f'Optimal k = {optimal_k}')

    plt.xlabel(xlabel if xlabel is not None else 'Number of Clusters (k)')
    plt.ylabel(ylabel if ylabel is not None else 'Inertia (Sum of Squared Distances)')
    plt.title(title if title is not None else 'Elbow Method for Optimal k')
    ax = plt.gca()
    if title_fontsize is not None:
        ax.title.set_fontsize(title_fontsize)
    if label_fontsize is not None:
        ax.xaxis.label.set_fontsize(label_fontsize)
        ax.yaxis.label.set_fontsize(label_fontsize)
    if show_legend is not False:
        legend = plt.legend(loc=legend_loc, fontsize=legend_fontsize)
        if font_family is not None:
            for text in legend.get_texts():
                text.set_fontfamily(font_family)
    if tick_fontsize is not None:
        ax.tick_params(labelsize=tick_fontsize)
    if font_family is not None:
        for text in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            text.set_fontfamily(font_family)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if facecolor is not None:
        ax.figure.set_facecolor(facecolor)
        ax.set_facecolor(facecolor)
    plt.grid(True if gridvisible is None else gridvisible)
    plt.savefig(outfile_path + 'elbow_plot' + ('.' + file_format if file_format is not None else ''),
                dpi=dpi, format=file_format)
    plt.close()

    return optimal_k

# Dim reduction cross-validation metrics
# Dim reduction cross-validation metrics
def bubble_grid_manifoldlearning(UMAP_opt_dataframe,
                                 xlabel=None, ylabel=None, title=None,
                                 cbar_label=None, cmap=None, color_palette=None,
                                 savepath=None, dpi=600,
                                 figsize=None, title_fontsize=None, label_fontsize=None,
                                 tick_fontsize=None, font_family=None, marker_size=None,
                                 marker=None, alpha=None, linewidth=None,
                                 show_colorbar=None, xlim=None, ylim=None,
                                 facecolor=None, file_format=None):
    """
    Scatter "bubble grid" for a UMAP hyperparameter sweep.

    Parameters
    ----------
    UMAP_opt_dataframe : pandas.DataFrame
        Columns required:
          - 'n_neighbors' (int)
          - 'min_dist' (float)
          - 'pearson_r' (float), or 'trustworthiness score' (float) as a fallback.
          - 'bubble_size' (float): precomputed marker areas (points^2) to use for s=.
    xlabel, ylabel, title : str or None
        Axis/title labels. Defaults: 'N. Neighbors', 'Min Dist', 'UMAP Hyperparameter Sweep'.
    cbar_label : str or None
        Colorbar label. Default 'Pearson r'; the fallback uses 'trustworthiness score'.
    cmap : matplotlib.colors.Colormap or None
        Base colormap for coloring by the score. Default is cm.magma_r.
        Ignored if `color_palette` is provided.
    color_palette : sequence or matplotlib Colormap, optional
        Simple override for `cmap`. If given a list/tuple/array of colors,
        a colormap is constructed from it; if given a Colormap, it is used directly.
    savepath : str or None
        Full path (including filename) to save the figure. Defaults to cwd.
        The trustworthiness fallback appends ``'_umap_sweep'``.
    dpi : int
        Dots-per-inch for saving (default 600).

    figsize : tuple of float or None, optional, default=None
        Figure size in inches; None keeps the current figure size.
    title_fontsize, label_fontsize, tick_fontsize : float or None, optional, default=None
        Title, axis-label, and tick sizes; None keeps the existing sizes.
    font_family : str or None, optional, default=None
        Font family for title, axis labels, and ticks.
    marker_size : float or array-like or None, optional, default=None
        Marker areas in points squared; None uses the 'bubble_size' column.
    marker : str or None, optional, default=None
        Scatter marker style; None uses the Matplotlib default.
    alpha : float or None, optional, default=None
        Marker opacity; None uses the Matplotlib default.
    linewidth : float or None, optional, default=None
        Marker edge width in points; None uses the Matplotlib default.
    show_colorbar : bool or None, optional, default=None
        Whether to show the score colorbar; None keeps it visible.
    xlim, ylim : tuple of float or None, optional, default=None
        Axis limits; None keeps automatic limits.
    facecolor : color or None, optional, default=None
        Figure and axes background; None keeps the existing backgrounds.
    file_format : str or None, optional, default=None
        Output format, e.g. 'svg'; the supplied full path is unchanged.
        The fallback appends the format extension; None keeps default saving.

    Returns
    -------
    None
    """


    # Defaults
    # color_palette overrides cmap; also support passing sequences via `cmap`
    if color_palette is not None:
        cmap = _as_colormap(color_palette)
    elif color_palette is None:
        cmap = cmap if cmap is not None else cm.magma_r

    xlabel = xlabel if xlabel is not None else 'N. Neighbors'
    ylabel = ylabel if ylabel is not None else 'Min Dist'
    title  = title  if title  is not None else 'UMAP Hyperparameter Sweep'
    fallback_cbar_label = cbar_label if cbar_label is not None else 'trustworthiness score'
    cbar_label = cbar_label if cbar_label is not None else 'Pearson r'
    savepath = savepath if savepath is not None else os.getcwd()
    if figsize is not None:
        plt.gcf().set_size_inches(figsize)
    
    try:
        scatter = plt.scatter(
            x=UMAP_opt_dataframe['n_neighbors'],
            y=UMAP_opt_dataframe['min_dist'],
            s=UMAP_opt_dataframe['bubble_size'] if marker_size is None else marker_size,
            c=UMAP_opt_dataframe['pearson_r'],
            cmap=cmap, marker=marker, alpha=alpha, linewidths=linewidth
        )

        # exact ticks from the data
        xlvls = np.sort(UMAP_opt_dataframe['n_neighbors'].unique())
        ylvls = np.sort(UMAP_opt_dataframe['min_dist'].unique())
        ax = plt.gca()
        ax.set_xticks(xlvls)
        ax.set_yticks(ylvls)
        ax.tick_params(axis='x', labelrotation=90)

        # your existing discrete colorbar helper
        cbar = add_discrete_colorbar(scatter,
                                    labels=UMAP_opt_dataframe['pearson_r'],
                                    ax=ax, cmap=cmap, cbar_label=cbar_label)
        if show_colorbar is False:
            cbar.remove()

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if title_fontsize is not None:
            ax.title.set_fontsize(title_fontsize)
        if label_fontsize is not None:
            ax.xaxis.label.set_fontsize(label_fontsize)
            ax.yaxis.label.set_fontsize(label_fontsize)
        if tick_fontsize is not None:
            ax.tick_params(labelsize=tick_fontsize)
        if font_family is not None:
            for text in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
                text.set_fontfamily(font_family)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        if facecolor is not None:
            ax.figure.set_facecolor(facecolor)
            ax.set_facecolor(facecolor)

        plt.savefig(savepath, dpi=dpi, bbox_inches='tight', format=file_format)
        plt.close()
        return

    except:
        scatter = plt.scatter(
            x=UMAP_opt_dataframe['n_neighbors'],
            y=UMAP_opt_dataframe['min_dist'],
            s=UMAP_opt_dataframe['bubble_size'] if marker_size is None else marker_size,
            c=UMAP_opt_dataframe['trustworthiness score'],
            cmap=cmap, marker=marker, alpha=alpha, linewidths=linewidth
        )
        cbar_label=fallback_cbar_label

        xlvls = np.sort(UMAP_opt_dataframe['n_neighbors'].unique())
        ylvls = np.sort(UMAP_opt_dataframe['min_dist'].unique())
        ax = plt.gca()
        ax.set_xticks(xlvls)
        ax.set_yticks(ylvls)
        ax.tick_params(axis='x', labelrotation=90)

        # your existing discrete colorbar helper
        cbar = add_discrete_colorbar(scatter,
                                    labels=UMAP_opt_dataframe['trustworthiness score'],
                                    ax=ax, cmap=cmap, cbar_label=cbar_label)
        if show_colorbar is False:
            cbar.remove()

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if title_fontsize is not None:
            ax.title.set_fontsize(title_fontsize)
        if label_fontsize is not None:
            ax.xaxis.label.set_fontsize(label_fontsize)
            ax.yaxis.label.set_fontsize(label_fontsize)
        if tick_fontsize is not None:
            ax.tick_params(labelsize=tick_fontsize)
        if font_family is not None:
            for text in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
                text.set_fontfamily(font_family)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        if facecolor is not None:
            ax.figure.set_facecolor(facecolor)
            ax.set_facecolor(facecolor)

        plt.savefig(savepath+'_umap_sweep' + ('.' + file_format if file_format is not None else ''),
                    dpi=dpi, bbox_inches='tight', format=file_format)
        plt.close()
        return

# Circos plots
def get_Circos_coordinates(residue, gcircle):
    """
    Create chord endpoints anchored at the middle of a residue arc.

    Parameters
    ----------
    residue : str or int
        Residue arc identifier present in `gcircle`. If int, it will be looked
        up as a string (e.g., `'42'`).

    gcircle : py.Gcircle
        A PyCircos `Gcircle` object that already contains arcs.

    Returns
    -------
    tuple
        A 4-tuple `(arc_id, start_pos, end_pos, radial)` suitable for
        `Gcircle.chord_plot(...)`, where start and end positions are the arc
        midpoint and the radial anchor is 550.

    Notes
    -----
    Assumes the arc exists in `gcircle._garc_dict`. Chords are placed at arc midpoints.

    Examples
    --------
    >>> arc = get_Circos_coordinates('45', circle)
    >>> # later: circle.chord_plot(arc, other_arc, linewidth=1.5, facecolor='k')
    """
    arc = gcircle._garc_dict[str(residue)]
    mid_position = arc.size * 0.5
    raxis_position = 550
    return (residue, mid_position, mid_position, raxis_position)

def make_MDCircos_object(residue_indexes, figsize=None, label_fontsize=None,
                         linewidth=None, facecolor=None):
    """
    Build a PyCircos `Gcircle` with arcs for the provided residues.

    Arc sizing, label size, and figure size are coarsely adapted to the number
    of residues to keep visuals legible for both small and large sets.

    Parameters
    ----------
    residue_indexes : list of (str or int)
        Residue identifiers to add as arcs. Stored as strings internally.

    figsize : tuple of float or None, optional, default=None
        Figure size in inches; None keeps the size chosen by residue count.
    label_fontsize : float or None, optional, default=None
        Residue-label size; None keeps the size chosen by residue count.
    linewidth : float or None, optional, default=None
        Arc edge width in points; None keeps 0.1.
    facecolor : color or None, optional, default=None
        Figure and axes background; None keeps the existing backgrounds.

    Returns
    -------
    py.Gcircle
        A `Gcircle` with arcs added and `set_garcs()` already called.

    Notes
    -----
    For small sets (<= 50 residues) a compact 6×6 figure is used; for larger
    sets a 10×10 figure with narrower labels and bigger arc sizes is used.
    """
    if len(residue_indexes) <= 50:
        circle = py.Gcircle(figsize=figsize if figsize is not None else (6, 6))
        plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)

        for index in residue_indexes:
            circle.add_garc(
                py.Garc(
                    arc_id=str(index),
                    facecolor='#FFFFFF',
                    edgecolor='#000000',
                    label=str(index),
                    label_visible=True,
                    labelposition=40,
                    labelsize=6 if label_fontsize is None else label_fontsize,
                    size=10,
                    interspace=0,
                    linewidth=.1 if linewidth is None else linewidth
                )
            )
        circle.set_garcs()

    if len(residue_indexes) > 50:
        circle = py.Gcircle(figsize=figsize if figsize is not None else (10, 10))
        plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)

        for index in residue_indexes:
            circle.add_garc(
                py.Garc(
                    arc_id=str(index),
                    facecolor='#FFFFFF',
                    edgecolor='#000000',
                    label=str(index),
                    label_visible=True,
                    labelposition=30,
                    labelsize=2 if label_fontsize is None else label_fontsize,
                    size=100,
                    interspace=4,
                    linewidth=.1 if linewidth is None else linewidth
                )
            )

    circle.set_garcs()
    if facecolor is not None:
        circle.figure.set_facecolor(facecolor)
        circle.ax.set_facecolor(facecolor)
    return circle

def mdcircos_graph(empty_circle, residue_dict, savepath=os.getcwd()+'mdcircos_graph',
                   scale_factor=5, colormap=cm.magma_r, dpi=600,
                   title=None, title_fontsize=None, show_colorbar=None,
                   cbar_label=None, cbar_fontsize=None, cbar_tick_fontsize=None,
                   facecolor=None, file_format=None):
    """
    Draw chords on a PyCircos circle from pairwise weights and save images.

    Creates a chord diagram on `empty_circle` using `residue_dict` where keys
    are residue pair strings ``'i-j'`` and values are magnitudes (signed allowed).
    By default, saves the diagram as ``savepath + '.png'`` and a separate colorbar image
    as ``savepath + '_colorbar.png'``.

    Parameters
    ----------
    empty_circle : py.Gcircle
        A `Gcircle` that already has arcs for all residues referenced by keys
        in `residue_dict`.

    residue_dict : dict[str, float]
        Mapping from pair key ``'i-j'`` to a numeric magnitude (used for both
        chord color and line width after normalization). Must contain at least
        one nonzero magnitude; zero-weight pairs are skipped.

    savepath : str, default=os.getcwd()+'mdcircos_graph'
        Output *prefix* for image files.

    scale_factor : float, default=5
        Multiplier for the normalized chord linewidths.

    colormap : matplotlib.colors.Colormap or None, default=cm.magma_r
        Colormap used for chord colors and the separate colorbar.
        If None, uses `cm.plasma`.

    dpi : int, default=600
        Dots-per-inch used when saving the figures.

    title : str or None, optional, default=None
        Diagram title; None keeps the existing title.
    title_fontsize : float or None, optional, default=None
        Diagram title size; None uses the Matplotlib default.
    show_colorbar : bool or None, optional, default=None
        Whether to save a separate colorbar; None keeps it enabled.
    cbar_label : str or None, optional, default=None
        Colorbar label; None keeps 'Directional Difference'.
    cbar_fontsize, cbar_tick_fontsize : float or None, optional, default=None
        Colorbar label and tick sizes; None keeps the existing sizes.
    facecolor : color or None, optional, default=None
        Diagram and colorbar figure backgrounds; None keeps existing colors.
    file_format : str or None, optional, default=None
        Output format and extension, e.g. 'svg'; None keeps '.png'.

    Returns
    -------
    None
        Saves figures to disk and closes both figures.

    Notes
    -----
    - Colors are min-max normalized over the raw (signed) values; widths use
      min-max over nonzero absolute values for aesthetics.
    - Pair keys are split on '-' to look up per-residue arc anchors.

    Examples
    --------
    >>> circle = make_MDCircos_object(['10','20','30'])
    >>> weights = {'10-20': 0.4, '20-30': -0.2}
    >>> mdcircos_graph(circle, weights, savepath='/tmp/example')
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize
    import numpy as np

    # Normalize the colors based on the values provided
    vals = list(residue_dict.values())
    vmin, vmax = min(vals), max(vals)
    color_norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = colormap if colormap is not None else cm.plasma
    hex_color_map = {k: cmap(color_norm(v)) for k, v in residue_dict.items()}

    # Width normalization on the absolute values via min–max
    abs_vals = [abs(v) for v in vals if v != 0]
    min_abs, max_abs = min(abs_vals), max(abs_vals)
    denom = max_abs - min_abs if max_abs != min_abs else 1.0

    width_norm = {k: (abs(v) - min_abs) / denom for k, v in residue_dict.items()}

    # Draw chords
    for key, value in residue_dict.items():
        if value == 0:
            continue
        res1, res2 = key.split('-')
        arc1 = get_Circos_coordinates(res1, empty_circle)
        arc2 = get_Circos_coordinates(res2, empty_circle)
        color = hex_color_map[key]
        lw = width_norm[key] * scale_factor
        empty_circle.chord_plot(arc1, arc2, linewidth=lw, facecolor=color, edgecolor=color)

    if title is not None:
        empty_circle.ax.set_title(title)
    if title_fontsize is not None:
        empty_circle.ax.title.set_fontsize(title_fontsize)
    if facecolor is not None:
        empty_circle.figure.set_facecolor(facecolor)
        empty_circle.ax.set_facecolor(facecolor)
    extension = '.png' if file_format is None else '.' + file_format
    empty_circle.figure.savefig(savepath + extension, dpi=dpi, bbox_inches="tight", format=file_format)
    plt.close(empty_circle.figure)
    if show_colorbar is False:
        return
    
    # Separate colorbar
    fig_cb, ax_cb = plt.subplots(figsize=(1.5, 4))
    sm = cm.ScalarMappable(cmap=cmap, norm=color_norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=ax_cb)
    ticks = np.linspace(vmin, vmax, num=6)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.2f}" for t in ticks])
    cbar.set_label("Directional Difference" if cbar_label is None else cbar_label)
    if cbar_fontsize is not None:
        cbar.ax.yaxis.label.set_fontsize(cbar_fontsize)
    if cbar_tick_fontsize is not None:
        cbar.ax.tick_params(labelsize=cbar_tick_fontsize)
    if facecolor is not None:
        fig_cb.set_facecolor(facecolor)
        ax_cb.set_facecolor(facecolor)
    fig_cb.savefig(savepath + "_colorbar" + extension, dpi=dpi, bbox_inches="tight", format=file_format)
    plt.close(fig_cb)

def extract_properties_from_weightsdf(pca_table):
    """
    Parse a Systems Analysis weights table into residue IDs and per-PC weight mappings.

    Parameters
    ----------
    pca_table : pandas.DataFrame
        Must contain at least:
        - 'Comparisons' : str, residue pair keys like ``'i-j'``.
        - 'PC1_magnitude' : float
        - 'PC2_magnitude' : float

    Returns
    -------
    residues : list of str
        Unique residue IDs encountered in 'Comparisons', in first-appearance order.

    PC1_weight_dict : dict[str, float]
        PC1 magnitude for each residue pair ``'i-j'``.

    PC2_weight_dict : dict[str, float]
        PC2 magnitude for each residue pair ``'i-j'``.

    Notes
    -----
    Keys are preserved exactly; inverse pairs (``'i-j'`` vs ``'j-i'``) are not merged.
    """
    comps = pca_table['Comparisons'].astype(str)
    sides = comps.str.split('-', n=1, expand=True)
    residues = (sides.stack().str.strip().dropna().unique())
    residues = [str(x) for x in residues]
    PC1_weight_dict = pca_table.set_index('Comparisons')['PC1_magnitude'].to_dict()
    PC2_weight_dict = pca_table.set_index('Comparisons')['PC2_magnitude'].to_dict()
    return residues, PC1_weight_dict, PC2_weight_dict

def create_MDcircos_from_weightsdf(PCA_ranked_weights, outfilepath=None, dpi=600,
                                   figsize=None, label_fontsize=None, colormap=None,
                                   scale_factor=None, show_colorbar=None, cbar_label=None,
                                   facecolor=None, file_format=None):
    """
    Create and save MD-circos diagrams for PC1 and PC2 magnitudes from a weights table.

    Parameters
    ----------
    PCA_ranked_weights : pandas.DataFrame
        Must include 'Comparisons', 'PC1_magnitude', and 'PC2_magnitude' columns.

    outfilepath : str or None, default=None
        Output *prefix* directory/path. If None, uses `os.getcwd()`. The function
        appends the stems:
            - 'PC1_magnitudeviz'
            - 'PC2_magnitudeviz'
        before adding file extensions.

    dpi : int, default=600
        Dots-per-inch used when saving the generated figures.

    figsize : tuple of float or None, optional, default=None
        Diagram size in inches; None keeps the size chosen by residue count.
    label_fontsize : float or None, optional, default=None
        Residue-label size; None keeps the size chosen by residue count.
    colormap : matplotlib.colors.Colormap or None, optional, default=None
        Chord and colorbar colormap; None keeps cm.magma_r.
    scale_factor : float or None, optional, default=None
        Normalized chord-width multiplier; None keeps 5.
    show_colorbar : bool or None, optional, default=None
        Whether to save separate colorbars; None keeps them enabled.
    cbar_label : str or None, optional, default=None
        Colorbar label; None keeps 'Directional Difference'.
    facecolor : color or None, optional, default=None
        Figure and axes background; None keeps the existing backgrounds.
    file_format : str or None, optional, default=None
        Output format and extension, e.g. 'svg'; None keeps '.png'.

    Returns
    -------
    None
        Saves the figures and colorbars to disk.

    Notes
    -----
    Both PC1 and PC2 visualizations share the same arc layout constructed from
    the residue IDs present in 'Comparisons'.
    """
    outfilepath = outfilepath if outfilepath is not None else os.getcwd()
    
    res_indexes, PC1_magnitude_dict, PC2_magnitude_dict = extract_properties_from_weightsdf(PCA_ranked_weights)
    pc1_circos_object = make_MDCircos_object(res_indexes, figsize=figsize,
                                           label_fontsize=label_fontsize, facecolor=facecolor)
    pc2_circos_object = make_MDCircos_object(res_indexes, figsize=figsize,
                                           label_fontsize=label_fontsize, facecolor=facecolor)
    mdcircos_graph(pc1_circos_object, PC1_magnitude_dict, outfilepath + 'PC1_magnitudeviz', dpi=dpi,
                   colormap=cm.magma_r if colormap is None else colormap,
                   scale_factor=5 if scale_factor is None else scale_factor,
                   show_colorbar=show_colorbar, cbar_label=cbar_label,
                   facecolor=facecolor, file_format=file_format)
    mdcircos_graph(pc2_circos_object, PC2_magnitude_dict, outfilepath + 'PC2_magnitudeviz', dpi=dpi,
                   colormap=cm.magma_r if colormap is None else colormap,
                   scale_factor=5 if scale_factor is None else scale_factor,
                   show_colorbar=show_colorbar, cbar_label=cbar_label,
                   facecolor=facecolor, file_format=file_format)
    return

# Embedding-space visualizations
def create_2d_color_mappings(
    labels=([80] * 20) + ([160] * 10),
    colors_list=('purple', 'orange', 'green', 'yellow', 'blue',
                 'red', 'pink', 'cyan', 'grey', 'brown'),
    dpi=600,
):
    """
    Produce a list of colors for 2-D scatter points given discrete labels.

    Parameters
    ----------
    labels : array-like of shape (n_samples,), default=([80]*20)+([160]*10)
        Discrete labels per sample (e.g., cluster IDs).

    colors_list : sequence of str, default=('purple','orange','green','yellow',
                                            'blue','red','pink','cyan','grey','brown')
        Palette to cycle through for unique labels.

    dpi : int, default=600
        Unused in this helper (kept for API consistency with plotting functions).

    Returns
    -------
    list[str]
        A color per sample.

    Examples
    --------
    >>> labels = [0, 0, 1, 2, 2, 2]
    >>> colors = create_2d_color_mappings(labels)
    """
    label_dict = {}
    i = 0
    for label in labels:
        if label not in label_dict:
            label_dict[label] = colors_list[i % len(colors_list)]
            i += 1
    return [label_dict[i] for i in labels]

def visualize_reduction(embedding_coordinates,
                        cbar_type=None,
                        color_mappings=None,
                        savepath=os.getcwd(),
                        title=None,
                        cmap=None,
                        axis_one_label=None,
                        axis_two_label=None,
                        cbar_label=None,
                        gridvisible=False,
                        color_palette=None,
                        dpi=600,
                        ax=None,
                        show_colorbar=True,
                        norm=None,
                        global_colorbar=False,
                        global_colorbar_ticks=None,
                        figsize=None, title_fontsize=None, label_fontsize=None,
                        tick_fontsize=None, font_family=None, marker_size=None,
                        marker=None, alpha=None, edgecolor=None, linewidth=None,
                        legend_labels=None, legendtitle=None, legend_loc=None,
                        legend_fontsize=None, show_legend=None, cbar_ticklabels=None,
                        cbar_fontsize=None, cbar_tick_fontsize=None, xlim=None,
                        ylim=None, facecolor=None, file_format=None):
    """
    Plot a 2-D embedding (e.g., PCA/UMAP) as a scatter with optional
    coloring, colorbars, and support for multi-panel figures.

    Parameters
    ----------
    embedding_coordinates : numpy.ndarray of shape (n_samples, 2)
        The 2D coordinates to plot.

    cbar_type : {'discrete', 'continous'} or None, default=None
        Desired colorbar behavior. If None, defaults to 'discrete'.
        The continuous option currently uses the spelling 'continous'.

    color_mappings : array-like of shape (n_samples,) or None, default=None
        Numeric values or categorical strings used to color points.
        - With 'discrete' and < 250 unique values, discrete coloring
          is applied.
        - With 'continous' and > 250 unique values, continuous coloring
          is applied.
        - If None, points are colored by their index (0..n_samples-1).
        - Other combinations do not draw points.

    savepath : str, default=os.getcwd()
        Full output path including filename. Matplotlib adds its default
        extension if omitted. Only used when ax is None.

    title : str or None, default=None
        Figure title. If None, the existing title is unchanged.

    cmap : str or matplotlib.colors.Colormap or sequence or None, default=None
        Base colormap. If None, uses cm.magma_r.
        If a sequence is passed, it is converted to a Colormap.
        Ignored when color_palette is provided.

    axis_one_label : str or None, default=None
        X-axis label. If None, the existing label is unchanged.

    axis_two_label : str or None, default=None
        Y-axis label. If None, the existing label is unchanged.

    cbar_label : str or None, default=None
        Colorbar label. If None, individual discrete colorbars use
        'Value', while continuous and global colorbars are unlabeled.

    gridvisible : bool, default=False
        If True, show a background grid.

    color_palette : sequence of color specs or matplotlib.colors.Colormap or None, default=None
        User-supplied palette that overrides cmap.
        - With non-empty color_mappings, builds a ListedColormap.
        - Otherwise, builds a LinearSegmentedColormap.
        - If a Colormap object is supplied, it is used directly.

    dpi : int, default=600
        Dots per inch used when creating and saving standalone figures.
        Also passed to internal tick and colorbar formatting functions.

    ax : matplotlib.axes.Axes or None, default=None
        Existing axes on which to draw the embedding.
        If None, creates a standalone figure. If provided, plots on
        the supplied axes without saving or closing the parent figure.

    show_colorbar : bool, default=True
        Whether to display an individual colorbar.
        Ignored when global_colorbar or show_legend is True.

    norm : matplotlib.colors.Normalize or None, default=None
        Normalization used to map color values to the colormap.
        If None, Matplotlib determines the normalization automatically.
        Visible individual colorbars replace this normalization with their own.
        Suppress individual colorbars or use a legend to retain the supplied norm.
        A shared normalization is required when global_colorbar is True.

    global_colorbar : bool, default=False
        If True, creates a single horizontal colorbar shared across
        the axes of the parent figure and suppresses individual
        colorbars. The global colorbar is created only once per figure.
        Requires ax and norm to be provided. All participating subplots
        must use the same colormap and normalization.

    global_colorbar_ticks : array-like or None, default=None
        Tick locations for the global colorbar. If None, Matplotlib
        determines the tick locations automatically.
        Only used when global_colorbar is True.

    figsize : tuple of float or None, optional, default=None
        Figure width and height in inches. None retains 16 x 12 for standalone
        figures or the current size for supplied axes.

    title_fontsize, label_fontsize : float or None, optional, default=None
        Title and axis label sizes in points. None retains 20 points.

    tick_fontsize : float or None, optional, default=None
        Axis tick label size in points. None retains the Matplotlib default.

    font_family : str or None, optional, default=None
        Font family for title, axis labels, ticks, legend and colorbar.
        None retains existing fonts. Existing text weights and styles are retained.

    marker_size : float or array-like or None, optional, default=None
        Marker area in points squared. None retains the Matplotlib default.

    marker : str or matplotlib.markers.MarkerStyle or None, optional, default=None
        Scatter marker style. None retains the Matplotlib default.

    alpha : float or None, optional, default=None
        Marker opacity from 0 to 1. None retains 0.6.

    edgecolor : color or array-like or None, optional, default=None
        Marker edge color. None retains the Matplotlib default.

    linewidth : float or array-like or None, optional, default=None
        Marker edge width in points. None retains the Matplotlib default.

    legend_labels : dict or None, optional, default=None
        Display names keyed by every original category. Enables the legend
        unless show_legend is False, which is an invalid combination.

    legendtitle : str or None, optional, default=None
        Categorical legend title. None leaves it untitled.

    legend_loc : str, int or tuple or None, optional, default=None
        Matplotlib legend location. None uses 'best'.

    legend_fontsize : float or None, optional, default=None
        Legend text size in points. None retains the Matplotlib default.

    show_legend : bool or None, optional, default=None
        Show a categorical legend instead of an individual colorbar, using
        the discrete color mapping unless norm is supplied. None enables it
        only when legend_labels is supplied. Requires discrete color_mappings
        and no global colorbar.

    cbar_ticklabels : dict, sequence of str or None, optional, default=None
        Discrete colorbar names keyed by every category or in sorted unique
        category order. Requires a visible individual discrete colorbar.

    cbar_fontsize, cbar_tick_fontsize : float or None, optional, default=None
        Colorbar label and tick sizes in points. None retains existing sizes.

    xlim, ylim : tuple of float or None, optional, default=None
        Axis limits. None retains automatic limits.

    facecolor : color or None, optional, default=None
        Figure and axes background color. None retains existing colors.

    file_format : str or None, optional, default=None
        Standalone output format, e.g. 'svg'. None infers it from savepath.
        An explicit format leaves the supplied filename unchanged.

    Returns
    -------
    None
        If ax is None, saves the visualization to savepath and closes
        the figure. Otherwise, modifies the supplied axes in place.

    Notes
    -----
    - Standalone figures default to a size of 16 x 12 inches.
    - Axes spines are hidden; tick density is coarsened via set_ticks.
    - All subplot axes should be created before using global_colorbar.
    - The global colorbar uses the colormap, normalization, ticks,
      and label supplied during its first creation.
    - Global colorbars assume consistent color mappings across panels.
    - When ax is provided, figure layout, saving, and closing are
      the responsibility of the caller.
    """

    is_categorical = color_mappings is not None and len(color_mappings) > 0
    plot_values = color_mappings
    cbar_type = cbar_type if cbar_type is not None else 'discrete'
    show_legend = legend_labels is not None if show_legend is None else show_legend
    if show_legend and (not is_categorical or cbar_type != 'discrete' or global_colorbar):
        raise ValueError("Categorical legends require discrete color_mappings and no global colorbar.")
    if legend_labels is not None and (not isinstance(legend_labels, dict) or not show_legend):
        raise ValueError("legend_labels requires a dictionary and a visible legend.")
    if cbar_ticklabels is not None and (not is_categorical or cbar_type != 'discrete'
                                       or show_legend or not show_colorbar or global_colorbar):
        raise ValueError("cbar_ticklabels requires a visible individual discrete colorbar.")
    if is_categorical:
        categories, category_ids = np.unique(color_mappings, return_inverse=True)
        if legend_labels is not None and any(u not in legend_labels for u in categories):
            raise ValueError("legend_labels must include every category.")
        if len(categories) >= 250 and (show_legend or cbar_ticklabels is not None):
            raise ValueError("Discrete display labels require fewer than 250 categories.")
        string_labels = any(isinstance(u, (str, bytes)) for u in categories)
        if string_labels:
            plot_values = category_ids

    # If user supplies a dedicated palette, it overrides cmap
    if color_palette is not None:
        cmap = _as_colormap(color_palette, is_categorical)
    # Back-compat: if user passed a list/tuple/ndarray to cmap, make it a proper Colormap
    elif isinstance(cmap, (list, tuple, np.ndarray)):
        cmap = _as_colormap(cmap, is_categorical)
    # No colormap?
    elif cmap is None:
        cmap = cm.magma_r
    cmap = plt.get_cmap(cmap)

    labels_font_dict = {
        'family': 'monospace',
        'size': 20,
        'weight': 'bold',
        'style': 'italic',
        'color': 'black',
    }

    if global_colorbar and (ax is None or norm is None):
        raise ValueError("Global colorbars require ax and a shared norm.")

    standalone = ax is None

    if standalone:
        fig, ax = plt.subplots(figsize=(16, 12) if figsize is None else figsize, dpi=dpi)
    elif figsize is not None:
        ax.figure.set_size_inches(figsize)

    plt.sca(ax)
    scatter = None

    if color_mappings is not None:
        if cbar_type == 'discrete' and len(np.unique(color_mappings)) < 250:
            scatter = ax.scatter(embedding_coordinates[:, 0], embedding_coordinates[:, 1],
                                 c=plot_values, cmap=cmap, norm=norm, alpha=0.6 if alpha is None else alpha,
                                 s=marker_size, marker=marker, edgecolors=edgecolor, linewidths=linewidth)

            if show_colorbar and not global_colorbar and not show_legend:
                add_discrete_colorbar(scatter, color_mappings, cbar_label, ax, cmap=cmap, dpi=dpi,
                                      cbar_ticklabels=cbar_ticklabels, cbar_fontsize=cbar_fontsize,
                                      cbar_tick_fontsize=cbar_tick_fontsize, font_family=font_family)

        if cbar_type == 'continous' and len(np.unique(color_mappings)) > 250:
            scatter = ax.scatter(embedding_coordinates[:, 0], embedding_coordinates[:, 1],
                                 c=plot_values, cmap=cmap, norm=norm, alpha=0.6 if alpha is None else alpha,
                                 s=marker_size, marker=marker, edgecolors=edgecolor, linewidths=linewidth)

            if show_colorbar and not global_colorbar:
                add_continuous_colorbar(scatter, color_mappings, cbar_label, ax, cmap=cmap, dpi=dpi,
                                        cbar_fontsize=cbar_fontsize, cbar_tick_fontsize=cbar_tick_fontsize, font_family=font_family)

    if color_mappings is None:
        if cbar_type == 'discrete':
            print('Too many bins for discrete colormappings, transitioning to continous')

        values = np.arange(embedding_coordinates.shape[0])

        scatter = ax.scatter(embedding_coordinates[:, 0], embedding_coordinates[:, 1],
                             c=values, cmap=cmap, norm=norm, alpha=0.6 if alpha is None else alpha,
                             s=marker_size, marker=marker, edgecolors=edgecolor, linewidths=linewidth)

        if show_colorbar and not global_colorbar:
            add_continuous_colorbar(scatter, values, cbar_label, ax, cmap=cmap, dpi=dpi,
                                    cbar_fontsize=cbar_fontsize, cbar_tick_fontsize=cbar_tick_fontsize, font_family=font_family)

    if show_legend:
        if norm is None:
            scatter.set_array(category_ids)
            scatter.set_norm(BoundaryNorm(np.arange(-0.5, len(categories) + 0.5), cmap.N))
        legend_values = categories if norm is not None and not string_labels else np.arange(len(categories))
        handles = [plt.Line2D([], [], linestyle='', marker='o' if marker is None else marker,
                   color=scatter.cmap(scatter.norm(value)), alpha=scatter.get_alpha(),
                   label=str(u if legend_labels is None else legend_labels[u]))
                   for value, u in zip(legend_values, categories)]
        ax.legend(handles=handles, title=legendtitle,
                  loc='best' if legend_loc is None else legend_loc, fontsize=legend_fontsize)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.grid(visible=gridvisible)
    set_ticks(ax=ax, dpi=dpi)

    if title is not None:
        ax.set_title(title, fontdict=labels_font_dict)

    if axis_one_label is not None:
        ax.set_xlabel(axis_one_label, fontdict=labels_font_dict)

    if axis_two_label is not None:
        ax.set_ylabel(axis_two_label, fontdict=labels_font_dict)

    ax.tick_params(axis='x', colors='black')
    ax.tick_params(axis='y', colors='black')
    if title_fontsize is not None:
        ax.title.set_fontsize(title_fontsize)
    if label_fontsize is not None:
        ax.xaxis.label.set_fontsize(label_fontsize)
        ax.yaxis.label.set_fontsize(label_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(labelsize=tick_fontsize)
    if font_family is not None:
        texts = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
        if ax.get_legend() is not None:
            texts += [ax.get_legend().get_title(), *ax.get_legend().get_texts()]
        for text in texts:
            text.set_fontfamily(font_family)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if facecolor is not None:
        ax.set_facecolor(facecolor)
        ax.figure.set_facecolor(facecolor)

    # Create a single global colorbar for the parent figure
    if global_colorbar:
        fig = ax.figure

        if scatter is None:
            raise ValueError("No scatter plot available for global colorbar.")

        if not any(a.get_gid() == "mdsa_global_colorbar" for a in fig.axes):
            cbar = fig.colorbar(
                scatter,
                ax=fig.axes.copy(),
                orientation="horizontal",
                ticks=global_colorbar_ticks,
                fraction=0.05,
                pad=0.08
            )

            cbar.ax.set_gid("mdsa_global_colorbar")

            if cbar_label is not None:
                cbar.set_label(cbar_label)
            if cbar_fontsize is not None:
                cbar.ax.xaxis.label.set_fontsize(cbar_fontsize)
            if cbar_tick_fontsize is not None:
                cbar.ax.tick_params(labelsize=cbar_tick_fontsize)
            if font_family is not None:
                for text in [cbar.ax.xaxis.label, *cbar.ax.get_xticklabels()]:
                    text.set_fontfamily(font_family)

    if standalone:
        plt.tight_layout()
        plt.savefig(savepath, dpi=dpi, format=file_format)
        plt.close()

    return


# RMSD lineplots
def rmsd_lineplots(pandasdf=None, title='RMSD plot',
                   xgroupvar='window',
                   ygroupvar='rmsd',
                   xlab="window",
                   ylab="rmsd",
                   groupingvar='cluster',
                   cmap=cm.inferno_r,
                   cmap_is_colormap=True,
                   legendtitle='Cluster',
                   outfilepath=os.getcwd(),
                   dpi=600,
                   figsize=None, title_fontsize=None, label_fontsize=None,
                   tick_fontsize=None, font_family=None, linewidth=None,
                   linestyle=None, alpha=None, show_legend=None, legend_loc=None,
                   legend_fontsize=None, legend_labels=None, xlim=None, ylim=None,
                   facecolor=None, gridvisible=None, file_format=None):
    """
    Create a grouped line plot of RMSD (or similar metric) over a window variable.

    Parameters
    ----------
    pandasdf : pandas.DataFrame or None, default=None
        Data with at least the columns specified by `xgroupvar`, `ygroupvar`, and `groupingvar`.

    title : str, default='RMSD plot'
        Plot title.

    xgroupvar : str, default='window'
        Column used for the x-axis.

    ygroupvar : str, default='rmsd'
        Column used for the y-axis.

    xlab : str, default='window'
        X-axis label.

    ylab : str, default='rmsd'
        Y-axis label.

    groupingvar : str, default='cluster'
        Column used to form separate lines (and legend entries).

    cmap : str, sequence or matplotlib.colors.Colormap, default=cm.inferno_r
        Palette/colormap to use.

    cmap_is_colormap : bool, default=True
        If True, `cmap` must be a Matplotlib colormap object. If False,
        passes `cmap` directly to Seaborn as a palette.

    legendtitle : str, default='Cluster'
        Legend title.

    outfilepath : str, default=os.getcwd()
        Output *prefix* for the saved figure. The function appends ``'_rmsdlineplot'``.

    dpi : int, default=600
        Dots-per-inch used when saving the figure.

    figsize : tuple of float or None, optional, default=None
        Figure size in inches; None keeps (10, 8).
    title_fontsize, label_fontsize, tick_fontsize : float or None, optional, default=None
        Title, axis-label, and tick sizes; None keeps the existing sizes.
    font_family : str or None, optional, default=None
        Font family for title, axis labels, ticks, and legend.
    linewidth : float or None, optional, default=None
        Line width in points; None uses the Seaborn default.
    linestyle : str or None, optional, default=None
        Line style; None uses the Seaborn default.
    alpha : float or None, optional, default=None
        Line opacity; None uses the Seaborn default.
    show_legend : bool or None, optional, default=None
        Whether to show the group legend; None keeps it visible.
    legend_loc : str or int or None, optional, default=None
        Legend location; None keeps 'upper left' outside the axes.
    legend_fontsize : float or None, optional, default=None
        Legend text size; None uses the Matplotlib default.
    legend_labels : dict or None, optional, default=None
        Display labels keyed by raw grouping values; omitted keys keep their labels.
        Requires a dictionary and show_legend not False.
    xlim, ylim : tuple of float or None, optional, default=None
        Axis limits; None keeps the existing limits.
    facecolor : color or None, optional, default=None
        Figure and axes background; None keeps the existing backgrounds.
    gridvisible : bool or None, optional, default=None
        Grid visibility; None keeps the existing setting.
    file_format : str or None, optional, default=None
        Output format and extension, e.g. 'svg'; None keeps default saving.

    Returns
    -------
    None
        Saves the line plot and closes the figure.
    """
    if legend_labels is not None and (not isinstance(legend_labels, dict) or show_legend is False):
        raise ValueError("legend_labels requires a dictionary and a visible legend.")
    if cmap_is_colormap:
        n_colors = pandasdf[groupingvar].nunique()
        cmap = [cmap(i) for i in np.linspace(0, 1, n_colors)]

    # if cmap_is_string, just pass it through (Seaborn handles it)
    # if both False, cmap will be used as-is

    plt.figure(figsize=figsize if figsize is not None else (10, 8))
    line_kws = {key: value for key, value in
                [('linewidth', linewidth), ('linestyle', linestyle), ('alpha', alpha)]
                if value is not None}
    if legend_labels is not None:
        line_kws['legend'] = 'full'
    sns.lineplot(
        data=pandasdf,
        x=xgroupvar,
        y=ygroupvar,
        hue=groupingvar,
        palette=cmap,
        **line_kws
    )

    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_visible(False)
    
    # show ticks where theres actually have windows
    unique_x = np.sort(pd.to_numeric(pandasdf[xgroupvar], errors="coerce").dropna().unique())
    ax.set_xticks(unique_x)                          # ticks exactly at your windows
    ax.set_xlim(unique_x.min(), unique_x.max())      # trim extra space
    ax.minorticks_off()                              # no half-step minor ticks

    # (optional) pretty integer labels if they’re whole numbers
    ax.set_xticklabels([str(int(x)) if float(x).is_integer() else f"{x:g}" for x in unique_x])

    if show_legend is False:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    else:
        handles, labels = ax.get_legend_handles_labels()
        if legend_labels is not None:
            hue_values = pandasdf[groupingvar].dropna()
            if isinstance(hue_values.dtype, pd.CategoricalDtype):
                hue_values = hue_values.cat.categories
            else:
                hue_values = hue_values.unique()
                if pd.api.types.is_numeric_dtype(hue_values.dtype) or all(
                        isinstance(value, (int, float, np.number)) for value in hue_values):
                    hue_values = np.sort(hue_values)
            labels = [legend_labels.get(value, label) for value, label in zip(hue_values, labels)]
        legend = plt.legend(handles, labels, title=legendtitle,
                            bbox_to_anchor=(1.0, 1) if legend_loc is None else None,
                            loc="upper left" if legend_loc is None else legend_loc,
                            fontsize=legend_fontsize)
        if font_family is not None:
            for text in [legend.get_title(), *legend.get_texts()]:
                text.set_fontfamily(font_family)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title)
    if title_fontsize is not None:
        ax.title.set_fontsize(title_fontsize)
    if label_fontsize is not None:
        ax.xaxis.label.set_fontsize(label_fontsize)
        ax.yaxis.label.set_fontsize(label_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(labelsize=tick_fontsize)
    if font_family is not None:
        for text in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            text.set_fontfamily(font_family)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if facecolor is not None:
        ax.figure.set_facecolor(facecolor)
        ax.set_facecolor(facecolor)
    if gridvisible is not None:
        ax.grid(visible=gridvisible)
    plt.savefig(outfilepath + '_rmsdlineplot' + ('.' + file_format if file_format is not None else ''),
                dpi=dpi, format=file_format)
    plt.close()
    return

# Contour plots
def contour_embedding_space(outfile_path, embeddingspace_coordinates, levels=10, thresh=0, bw_adjust=.5,
                            title=None, xlabel=None, ylabel=None, gridvisible=False, dpi=600,
                            figsize=None, cmap=None, show_colorbar=None, cbar_label=None,
                            title_fontsize=None, label_fontsize=None, tick_fontsize=None,
                            font_family=None, xlim=None, ylim=None, facecolor=None,
                            file_format=None):
    """
    Plot a density contour map over 2-D embedding coordinates and save to disk.

    Parameters
    ----------
    outfile_path : str or None
        Output path (file name). If None, uses current working directory.

    embeddingspace_coordinates : numpy.ndarray of shape (n_samples, 2)
        The 2-D embedding coordinates (e.g., PCA/UMAP).

    levels : int or sequence, default=10
        Number of contour levels, or explicit iso-proportion levels.

    thresh : float, default=0
        Lowest iso-proportion level to draw when `levels` is an integer.

    bw_adjust : float, default=0.5
        Bandwidth adjustment factor for KDE.

    title : str or None, default=None
        Plot title.

    xlabel, ylabel : str or None, default=None
        Axis labels.

    gridvisible : bool, default=False
        Whether to show the background grid.

    dpi : int, default=600
        Dots-per-inch used when saving the figure.

    figsize : tuple of float or None, optional, default=None
        Figure size in inches; None keeps the current figure size.
    cmap : str or matplotlib.colors.Colormap or None, optional, default=None
        Contour colormap; None keeps 'cividis'.
    show_colorbar : bool or None, optional, default=None
        Whether to show the density colorbar; None keeps it visible.
    cbar_label : str or None, optional, default=None
        Density colorbar label; None keeps it unlabeled.
    title_fontsize, label_fontsize, tick_fontsize : float or None, optional, default=None
        Title, axis-label, and tick sizes; None keeps the existing sizes.
    font_family : str or None, optional, default=None
        Font family for title, axis labels, and ticks.
    xlim, ylim : tuple of float or None, optional, default=None
        Axis limits; None keeps automatic limits.
    facecolor : color or None, optional, default=None
        Figure and axes background; None keeps the existing backgrounds.
    file_format : str or None, optional, default=None
        Output format, e.g. 'svg'; the supplied output path is unchanged.
        None keeps default saving.

    Returns
    -------
    None
        Saves the contour plot and closes the figure.

    Notes
    -----
    Convenience wrapper over `sns.kdeplot` with filled contours and colorbar.
    """
    outfile_path = outfile_path if outfile_path is not None else os.getcwd()
    gridvisible = gridvisible if gridvisible is not None else False
    if figsize is not None:
        plt.gcf().set_size_inches(figsize)

    sns.kdeplot(
        x=embeddingspace_coordinates[:, 0],
        y=embeddingspace_coordinates[:, 1],
        fill=True,
        cmap="cividis" if cmap is None else cmap,
        levels=levels,
        thresh=thresh,
        bw_adjust=bw_adjust,
        cbar=True if show_colorbar is None else show_colorbar,
        cbar_kws={'label': cbar_label} if cbar_label is not None else None
    )

    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_visible(False)

    if title:
        plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    if title_fontsize is not None:
        ax.title.set_fontsize(title_fontsize)
    if label_fontsize is not None:
        ax.xaxis.label.set_fontsize(label_fontsize)
        ax.yaxis.label.set_fontsize(label_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(labelsize=tick_fontsize)
    if font_family is not None:
        for text in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            text.set_fontfamily(font_family)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if facecolor is not None:
        ax.figure.set_facecolor(facecolor)
        ax.set_facecolor(facecolor)

    plt.grid(visible=gridvisible)
    plt.savefig(outfile_path, dpi=dpi, format=file_format)
    plt.close()
    return
