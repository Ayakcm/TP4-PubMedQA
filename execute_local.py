from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path('notebooks/TP4_PubMedQA.ipynb')
book = nbformat.read(path, as_version=4)
client = NotebookClient(book, timeout=900, kernel_name='python3')
with client.setup_kernel():
    for index, cell in enumerate(book.cells):
        if cell.cell_type == 'code':
            print('Running', index, flush=True)
            client.execute_cell(cell, index)
            nbformat.write(book, path)
            for output in cell.outputs:
                if output.output_type == 'stream':
                    print(output.text[:420], flush=True)
