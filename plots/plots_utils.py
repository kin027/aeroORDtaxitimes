GRAY = "#a7a9ac"
RED = "#ee352e"
GREEN = "#00933c"

def apply_branding(ax, title, subtitle, source="Source: Bureau of Transportation Statistics"):
    # Subtitle
    ax.annotate(
        subtitle,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 12), # 12pt above the top spine
        textcoords="offset points",
        ha="left",
        va="bottom",
        color=GRAY,
    )

    # Push title above however many lines the subtitle takes
    subtitle_lines = subtitle.count("\n") + 1
    title_y_offset = 15 + (subtitle_lines * 12)

    # Title
    ax.annotate(
        title,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, title_y_offset),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=18,
        fontweight="bold",
    )

    # Footer
    ax.annotate(
        source,
        xy=(0, 0),
        xycoords="axes fraction",
        xytext=(0, -48),  # 48pt below the bottom spine
        textcoords="offset points",
        ha="left",
        va="top",
        color=GRAY,
    )
