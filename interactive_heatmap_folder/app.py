from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="ElevanceSkills - Google Play Store Analytics Dashboard",
    layout="wide",
)


class _TabStopped(Exception):
    pass


def run_assignment(rel_path: str):
    file_path = Path(__file__).resolve().parent.parent / rel_path
    code = file_path.read_text(encoding="utf-8")

    orig_page_config = st.set_page_config
    orig_stop = st.stop

    def _noop(*args, **kwargs):
        return None

    def _stop_tab():
        raise _TabStopped()

    st.set_page_config = _noop
    st.stop = _stop_tab
    try:
        exec(
            compile(code, str(file_path), "exec"),
            {"__file__": str(file_path), "__name__": "__main__"},
        )
    except _TabStopped:
        pass
    finally:
        st.set_page_config = orig_page_config
        st.stop = orig_stop


st.sidebar.title("Navigation")
choice = st.sidebar.radio(
    "Select Assignment",
    [
        "Assignment 1: Clustered Heatmap",
        "Assignment 2: Sunburst Chart",
        "Assignment 3: Free vs Paid Radar",
        "Assignment 4: Calendar Heatmap",
        "Assignment 5: Hexbin Density",
        "Assignment 6: Streamgraph",
    ],
)

files = {
    "Assignment 1: Clustered Heatmap": "interactive_heatmap.py",
    "Assignment 2: Sunburst Chart": "assignment2_sunburst.py",
    "Assignment 3: Free vs Paid Radar": "data/assignment3_rander.py",
    "Assignment 4: Calendar Heatmap": "assignment4_calender.py",
    "Assignment 5: Hexbin Density": "assignment5_hexbin.py",
    "Assignment 6: Streamgraph": "assignment6_streamgraph.py",
}

run_assignment(files[choice])