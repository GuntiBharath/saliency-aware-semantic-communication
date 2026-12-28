"""
In-process Step-by-Step Jupyter Notebook Executor.
Executes all cells of Saliency_Aware_Semantic_Communication.ipynb,
capturing all stdout, stderr, pandas tables (as rich HTML and plain text),
and high-resolution matplotlib figures (as base64 PNGs) directly into the notebook.
"""

import io
import sys
import os
import uuid
import base64
import traceback
import nbformat
import nbformat.v4 as nbf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.path.join(BASE_DIR, "Saliency_Aware_Semantic_Communication.ipynb")

def execute_notebook(nb_path=NB_PATH):
    print("=" * 65)
    print("Executing Jupyter Notebook Step-by-Step:")
    print(f"Target: {nb_path}")
    print("=" * 65)

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    # Ensure all cells have valid IDs
    for cell in nb.cells:
        if "id" not in cell or not cell["id"]:
            cell["id"] = str(uuid.uuid4())[:8]

    exec_globals = {
        "__name__": "__main__",
        "__file__": nb_path,
    }

    execution_counter = 1

    for cell_idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue

        print(f"\n[Executing Code Cell {cell_idx}] (Execution count: {execution_counter})...")

        cell_outputs = []

        # Custom display handler for DataFrames and rich objects
        def custom_display(*args):
            for arg in args:
                if isinstance(arg, pd.DataFrame):
                    html_repr = arg.to_html(classes="dataframe", index=False)
                    plain_repr = str(arg)
                    cell_outputs.append(nbf.new_output("display_data", data={
                        "text/html": html_repr,
                        "text/plain": plain_repr
                    }))
                else:
                    cell_outputs.append(nbf.new_output("display_data", data={
                        "text/plain": str(arg)
                    }))

        exec_globals["display"] = custom_display

        # Matplotlib figure capture
        def capture_figures():
            figs = [plt.figure(num) for num in plt.get_fignums()]
            for fig in figs:
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
                buf.seek(0)
                b64_img = base64.b64encode(buf.read()).decode("utf-8")
                buf.close()
                w, h = fig.get_size_inches()
                dpi = fig.dpi
                cell_outputs.append(nbf.new_output("display_data", data={
                    "image/png": b64_img,
                    "text/plain": f"<Figure size {int(w*dpi)}x{int(h*dpi)} with {len(fig.axes)} Axes>"
                }))
            plt.close("all")

        def custom_show(*args, **kwargs):
            capture_figures()

        # Pre-process source lines (comment out IPython magics)
        raw_source = cell.source
        cleaned_lines = []
        for line in raw_source.splitlines():
            trimmed = line.strip()
            if trimmed.startswith("%") or trimmed.startswith("!"):
                cleaned_lines.append(f"# {line}")
            else:
                cleaned_lines.append(line)
        clean_code = "\n".join(cleaned_lines)

        # Redirect stdout and stderr
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        capture_stdout = io.StringIO()
        capture_stderr = io.StringIO()
        sys.stdout = capture_stdout
        sys.stderr = capture_stderr

        old_plt_show = plt.show
        plt.show = custom_show

        try:
            exec(clean_code, exec_globals)
            capture_figures()
        except Exception as e:
            plt.show = old_plt_show
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            traceback.print_exc()
            print(f"Error in Cell {cell_idx}: {e}")
            err_output = nbf.new_output(
                "error",
                ename=type(e).__name__,
                evalue=str(e),
                traceback=traceback.format_exc().splitlines()
            )
            cell_outputs.append(err_output)
            break
        finally:
            plt.show = old_plt_show
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        out_text = capture_stdout.getvalue()
        err_text = capture_stderr.getvalue()

        if out_text:
            cell_outputs.append(nbf.new_output("stream", name="stdout", text=out_text))

        if err_text:
            cell_outputs.append(nbf.new_output("stream", name="stderr", text=err_text))

        print(f"Cell {cell_idx} completed with {len(cell_outputs)} output item(s).")
        cell.outputs = cell_outputs
        cell.execution_count = execution_counter
        execution_counter += 1

    print("\nSaving populated notebook...")
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print(f"Successfully saved {nb_path} with all cell outputs, tables, and images!")

if __name__ == "__main__":
    execute_notebook()
