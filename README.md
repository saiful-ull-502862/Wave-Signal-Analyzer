# Wave Signal Analyzer

A powerful web-based interface for visualizing, analyzing, and comparing signal data from CSV and Excel files. Built with Python (Flask), Pandas, and Matplotlib.

## Features

### 1. Single File Analysis
*   **Time Domain Visualization**: Automatically plots all signal nodes with intelligent offsetting for clarity.
*   **FFT Analysis**: Perform Fast Fourier Transform analysis on your signals.
*   **Time Window Selection**: Isolate specific time segments (e.g., `0.0001s` to `0.0002s`) for focused FFT analysis.
*   **Customizable Parameters**:
    *   **Frequency Range**: Set Min/Max frequency (Hz).
    *   **Smoothing**: Apply moving average smoothing to FFT plots.
    *   **Resolution**: Adjust zero-padding multipliers for higher resolution frequency analysis.
*   **Interactive Updates**: Update parameters and regenerate plots instantly without re-uploading files.

### 2. Multi-File Comparator
*   **Batch Comparison**: Upload multiple files (CSV/Excel) simultaneously.
*   **Node Selection**: Choose specific signal nodes to compare across all files.
*   **Unified Analysis**: Apply the same Time Window and FFT settings to all compared signals.
*   **Downloadable Plots**: High-resolution downloads for both Time Domain and FFT plots.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/saiful-ull-502862/Wave-Signal-Analyzer.git
    cd Wave-Signal-Analyzer
    ```

2.  **Create a virtual environment (Optional but recommended)**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Start the application**:
    ```bash
    python3 app.py
    ```

2.  **Access the interface**:
    Open your web browser and go to:
    **[http://127.0.0.1:5001](http://127.0.0.1:5001)**

## Project Structure

*   `app.py`: Main Flask application logic.
*   `templates/`: HTML templates (`index.html`, `compare.html`).
*   `uploads/`: Temporary storage for uploaded files (automatically cleaned/ignored).
*   `requirements.txt`: Python dependencies.

## Requirements

*   Python 3.x
*   Flask
*   Pandas
*   Matplotlib
*   NumPy
*   OpenPyxl
