import matplotlib
matplotlib.use('Agg') # Use non-interactive backend

from flask import Flask, render_template, request, send_file
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
import uuid
import shutil
import os

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def setup_plot_style():
    plt.figure(figsize=(10, 12))
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.labelsize'] = 16
    plt.rcParams['xtick.labelsize'] = 14
    plt.rcParams['ytick.labelsize'] = 14

def generate_plot(df, filename):
    setup_plot_style()

    # Determine offset
    nodes = [col for col in df.columns if 'Node' in col]
    
    if not nodes:
        nodes = df.columns[1:] # Assume first col is Time

    # Calculate offset
    max_range = 0
    for node in nodes:
        try:
            r = df[node].max() - df[node].min()
            if r > max_range:
                max_range = r
        except:
            pass

    if max_range == 0:
        max_range = 1
        
    offset_step = max_range * 1.2

    # X-axis
    if 'Time' in df.columns:
        x_data = df['Time']
        xlabel = 'Time (s)'
    else:
        x_data = df.index
        xlabel = 'Index'

    for i, node in enumerate(nodes):
        y_shifted = df[node] + (i * offset_step)
        plt.plot(x_data, y_shifted, label=node, linewidth=2)

    plt.xlabel(xlabel)
    plt.ylabel('Amplitude (with Offset)')
    plt.title(f'Signals from {filename}')
    
    plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12, borderaxespad=0.)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=600, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf

def generate_fft_plot(df, filename, min_freq=30000, max_freq=65000, padding_mult=10, smoothing=1, time_start=None, time_end=None):
    setup_plot_style()

    nodes = [col for col in df.columns if 'Node' in col]
    if not nodes:
        nodes = df.columns[1:]

    if 'Time' in df.columns:
        time = df['Time'].values
        dt = time[1] - time[0]
        
        # Filter by time window if provided
        if time_start is not None and time_end is not None:
            mask = (df['Time'] >= time_start) & (df['Time'] <= time_end)
            df_window = df.loc[mask]
            if df_window.empty:
                # Fallback if invalid window
                df_window = df
        else:
            df_window = df
            
    else:
        # Assume 10MHz if no time column (fallback)
        dt = 1e-7 
        df_window = df # No time column to filter by (unless we use index, but let's stick to Time col for now)
        
    n = len(df_window)
    if n == 0:
        return None
    
    # Zero-pad to increase frequency resolution (smoothness via interpolation)
    n_padded = int(n * padding_mult)
    freq = np.fft.rfftfreq(n_padded, d=dt)
    
    ffts = {}
    for node in nodes:
        signal = df_window[node].values
        # Compute FFT with zero-padding
        fft_vals = np.abs(np.fft.rfft(signal, n=n_padded))
        # Normalize
        fft_vals = fft_vals / n 
        
        # Apply Moving Average Smoothing if requested
        if smoothing > 1:
            # Simple moving average
            kernel = np.ones(smoothing) / smoothing
            # Same mode to keep array size same
            fft_vals = np.convolve(fft_vals, kernel, mode='same')
            
        ffts[node] = fft_vals
        
    for node in nodes:
        plt.plot(freq, ffts[node], label=node, linewidth=2, alpha=0.8)

    # Set frequency window
    plt.xlim(min_freq, max_freq)
    
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    
    title = f'FFT ({min_freq/1000:.1f}-{max_freq/1000:.1f} kHz)'
    if time_start is not None:
        title += f'\nWindow: {time_start:.2e}s - {time_end:.2e}s'
    title += f' | Pad: {padding_mult}x | Smooth: {smoothing}'
    
    plt.title(title)
    
    plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12, borderaxespad=0.)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf

@app.route('/', methods=['GET', 'POST'])
def index():
    time_plot_url = None
    fft_plot_url = None
    filename = None
    uploaded_file_path = None
    
    # Defaults
    min_freq = 30000
    max_freq = 65000
    padding_mult = 15
    smoothing = 1
    time_start = None
    time_end = None
    
    if request.method == 'POST':
        # Check if a new file is uploaded
        file = request.files.get('file')
        uploaded_file_path = request.form.get('uploaded_file_path')
        
        # Update params from form
        try:
            min_freq = int(request.form.get('min_freq', 30000))
            max_freq = int(request.form.get('max_freq', 65000))
            padding_mult = int(request.form.get('padding_mult', 15))
            smoothing = int(request.form.get('smoothing', 1))
            
            ts_val = request.form.get('time_start')
            te_val = request.form.get('time_end')
            if ts_val and te_val:
                time_start = float(ts_val)
                time_end = float(te_val)
        except ValueError:
            pass
            
        # Handle New File Upload
        if file and file.filename != '':
            filename = file.filename
            
            # Save file to a session-like directory
            session_id = str(uuid.uuid4())
            session_dir = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
            os.makedirs(session_dir, exist_ok=True)
            
            uploaded_file_path = os.path.join(session_dir, filename)
            file.save(uploaded_file_path)
            
            # Initial Load: Generate Time Plot ONLY (as per request)
            try:
                if filename.endswith('.csv'):
                    df = pd.read_csv(uploaded_file_path)
                else:
                    df = pd.read_excel(uploaded_file_path)
                
                # Generate Time Domain Plot
                buf_time = generate_plot(df, filename)
                time_data = base64.b64encode(buf_time.getvalue()).decode('utf-8')
                time_plot_url = f"data:image/png;base64,{time_data}"
                
                # Set default time window from data
                if 'Time' in df.columns:
                    time_start = df['Time'].min()
                    time_end = df['Time'].max()
                
            except Exception as e:
                return render_template('index.html', error=str(e))
                
        # Handle Existing File (Update Params)
        elif uploaded_file_path and os.path.exists(uploaded_file_path):
            filename = os.path.basename(uploaded_file_path)
            try:
                if filename.endswith('.csv'):
                    df = pd.read_csv(uploaded_file_path)
                else:
                    df = pd.read_excel(uploaded_file_path)
                
                # Generate Time Domain Plot (Always show it)
                buf_time = generate_plot(df, filename)
                time_data = base64.b64encode(buf_time.getvalue()).decode('utf-8')
                time_plot_url = f"data:image/png;base64,{time_data}"
                
                # Generate FFT Plot (Now we have params)
                buf_fft = generate_fft_plot(df, filename, min_freq, max_freq, padding_mult, smoothing, time_start, time_end)
                if buf_fft:
                    fft_data = base64.b64encode(buf_fft.getvalue()).decode('utf-8')
                    fft_plot_url = f"data:image/png;base64,{fft_data}"
                
            except Exception as e:
                return render_template('index.html', error=str(e))

    return render_template('index.html', 
                           time_plot_url=time_plot_url, 
                           fft_plot_url=fft_plot_url, 
                           filename=filename,
                           uploaded_file_path=uploaded_file_path,
                           min_freq=min_freq, 
                           max_freq=max_freq,
                           padding_mult=padding_mult,
                           smoothing=smoothing,
                           time_start=time_start,
                           time_end=time_end)

def generate_comparison_plots(file_paths, selected_nodes, min_freq=30000, max_freq=65000, padding_mult=15, smoothing=1, time_start=None, time_end=None):
    setup_plot_style()
    
    plots = [] 
    
    print(f"Generating comparison plots for {len(file_paths)} files")
    
    # Load all dataframes and keep them ordered
    ordered_dfs = [] # List of (label, df)
    
    # We need to identify the reference dataframe (the first one) to determine column indices
    ref_df = None
    
    for i, path in enumerate(file_paths):
        filename = os.path.basename(path)
        try:
            if filename.endswith('.csv'):
                df = pd.read_csv(path)
            else:
                df = pd.read_excel(path)
            
            # Clean column names
            df.columns = df.columns.str.strip()
            
            # Determine label
            if '_' in filename:
                parts = filename.split('_', 1)
                original_name = parts[1]
                idx = parts[0]
                # Check for duplicates in currently loaded labels
                existing_labels = [l for l, d in ordered_dfs]
                label = f"{original_name} ({idx})" if original_name in existing_labels else original_name
            else:
                label = filename
            
            # Ensure unique
            existing_labels = [l for l, d in ordered_dfs]
            while label in existing_labels:
                label = f"{label}_"
            
            ordered_dfs.append((label, df))
            
            if i == 0:
                ref_df = df
                
            print(f"Loaded {label}. Cols: {len(df.columns)}")
        except Exception as e:
            print(f"Failed to load {filename}: {e}")
            continue
            
    if ref_df is None:
        return []

    for node in selected_nodes:
        node = node.strip()
        
        # Find index of this node in the reference file
        if node not in ref_df.columns:
            print(f"Selected node {node} not found in reference file! Skipping.")
            continue
            
        ref_col_idx = ref_df.columns.get_loc(node)
        
        # 1. Time Domain Comparison
        plt.figure(figsize=(10, 6))
        has_data = False
        
        for label, df in ordered_dfs:
            plot_col_name = None
            plot_data = None
            
            if node in df.columns:
                plot_col_name = node
                plot_data = df[node]
            else:
                # Fallback by index
                if len(df.columns) > ref_col_idx:
                    plot_col_name = df.columns[ref_col_idx]
                    plot_data = df.iloc[:, ref_col_idx]
                    # Update label to show mapping
                    label = f"{label} [{plot_col_name}]"
                else:
                    print(f"Cannot find matching column for {node} in {label}")
                    continue
            
            has_data = True
            if 'Time' in df.columns:
                plt.plot(df['Time'], plot_data, label=label, linewidth=2, alpha=0.8)
            else:
                plt.plot(plot_data, label=label, linewidth=2, alpha=0.8)
        
        if not has_data:
            plt.close()
            continue

        plt.title(f'Time Domain Comparison - {node}')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12, borderaxespad=0.)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        buf_time = io.BytesIO()
        plt.savefig(buf_time, format='png', dpi=600, bbox_inches='tight')
        buf_time.seek(0)
        time_data = base64.b64encode(buf_time.getvalue()).decode('utf-8')
        time_url = f"data:image/png;base64,{time_data}"
        plt.close()
        
        # 2. FFT Comparison
        plt.figure(figsize=(10, 6))
        for label, df in ordered_dfs:
            plot_data = None
            
            if node in df.columns:
                plot_data = df[node]
            else:
                # Fallback by index
                if len(df.columns) > ref_col_idx:
                    plot_col_name = df.columns[ref_col_idx]
                    plot_data = df.iloc[:, ref_col_idx]
                    label = f"{label} [{plot_col_name}]"
                else:
                    continue

            if 'Time' in df.columns:
                time = df['Time'].values
                dt = time[1] - time[0]
            else:
                dt = 1e-7
            
            # Filter by time window if provided
            if time_start is not None and time_end is not None and 'Time' in df.columns:
                mask = (df['Time'] >= time_start) & (df['Time'] <= time_end)
                df_window = df.loc[mask]
                if df_window.empty:
                    df_window = df
            else:
                df_window = df
            
            n = len(df_window)
            if n == 0:
                continue
                
            n_padded = int(n * padding_mult)
            freq = np.fft.rfftfreq(n_padded, d=dt)
            
            # Re-extract signal from windowed df
            if node in df_window.columns:
                signal = df_window[node].values
            else:
                # Fallback if node not in window (unlikely if in df)
                 if len(df_window.columns) > ref_col_idx:
                    signal = df_window.iloc[:, ref_col_idx].values
                 else:
                    continue

            fft_vals = np.abs(np.fft.rfft(signal, n=n_padded)) / n
            
            if smoothing > 1:
                kernel = np.ones(smoothing) / smoothing
                fft_vals = np.convolve(fft_vals, kernel, mode='same')
            
            plt.plot(freq, fft_vals, label=label, linewidth=2, alpha=0.8)
                
        plt.xlim(min_freq, max_freq)
        plt.title(f'FFT Comparison - {node} ({min_freq/1000:.1f}-{max_freq/1000:.1f} kHz)')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Magnitude')
        plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12, borderaxespad=0.)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        buf_fft = io.BytesIO()
        plt.savefig(buf_fft, format='png', dpi=300, bbox_inches='tight')
        buf_fft.seek(0)
        fft_data = base64.b64encode(buf_fft.getvalue()).decode('utf-8')
        fft_url = f"data:image/png;base64,{fft_data}"
        plt.close()
        
        plots.append({
            'node': node,
            'time_url': time_url,
            'fft_url': fft_url
        })
        
    return plots

@app.route('/compare', methods=['GET', 'POST'])
def compare():
    if request.method == 'POST':
        # Stage 1: File Upload
        if 'files' in request.files:
            files = request.files.getlist('files')
            if not files or files[0].filename == '':
                return render_template('compare.html', error="No files selected")
            
            session_id = str(uuid.uuid4())
            session_dir = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
            os.makedirs(session_dir, exist_ok=True)
            
            saved_paths = []
            nodes = []
            
            for i, file in enumerate(files):
                if file:
                    # Prepend index to ensure uniqueness on disk if user uploads same-named files
                    safe_filename = f"{i}_{file.filename}" 
                    path = os.path.join(session_dir, safe_filename)
                    file.save(path)
                    saved_paths.append(path)
            
            # Extract nodes from the first file
            if saved_paths:
                try:
                    print(f"Reading file for nodes: {saved_paths[0]}")
                    if saved_paths[0].endswith('.csv'):
                        df = pd.read_csv(saved_paths[0])
                    else:
                        df = pd.read_excel(saved_paths[0])
                    
                    df.columns = df.columns.str.strip() # Clean columns
                    print(f"Columns found: {df.columns.tolist()}")
                    nodes = [col for col in df.columns if 'Node' in col]
                    
                    if not nodes:
                        print("No 'Node' columns found. Using all columns except 'Time'.")
                        nodes = [col for col in df.columns if col != 'Time']
                        
                except Exception as e:
                    print(f"Error extracting nodes: {e}")
                    return render_template('compare.html', error=f"Error reading file to extract nodes: {e}")
            
            print(f"Nodes extracted: {nodes}")
            # Return original filenames for display
            display_names = [os.path.basename(p).split('_', 1)[1] for p in saved_paths]
            return render_template('compare.html', 
                                   nodes=nodes, 
                                   session_id=session_id, 
                                   filenames=display_names)
                                   
        # Stage 2: Generate Plots
        elif 'session_id' in request.form:
            session_id = request.form.get('session_id')
            selected_nodes = request.form.getlist('nodes')
            
            # Get params
            try:
                min_freq = int(request.form.get('min_freq', 30000))
                max_freq = int(request.form.get('max_freq', 65000))
                padding_mult = int(request.form.get('padding_mult', 15))
                smoothing = int(request.form.get('smoothing', 1))
                
                ts_val = request.form.get('time_start')
                te_val = request.form.get('time_end')
                time_start = float(ts_val) if ts_val else None
                time_end = float(te_val) if te_val else None
                
            except:
                min_freq, max_freq, padding_mult, smoothing = 30000, 65000, 15, 1
                time_start, time_end = None, None
            
            session_dir = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
            if not os.path.exists(session_dir):
                return render_template('compare.html', error="Session expired. Please upload files again.")
                
            file_paths = [os.path.join(session_dir, f) for f in os.listdir(session_dir) if not f.startswith('.')]
            # Sort file paths to maintain order (by index prefix)
            file_paths.sort(key=lambda x: int(os.path.basename(x).split('_')[0]))
            
            try:
                plots = generate_comparison_plots(file_paths, selected_nodes, min_freq, max_freq, padding_mult, smoothing, time_start, time_end)
                return render_template('compare.html', 
                                       plots=plots, 
                                       session_id=session_id, 
                                       nodes=selected_nodes, 
                                       show_form=False,
                                       min_freq=min_freq,
                                       max_freq=max_freq,
                                       padding_mult=padding_mult,
                                       smoothing=smoothing,
                                       time_start=time_start,
                                       time_end=time_end) 
            except Exception as e:
                return render_template('compare.html', error=f"Error generating plots: {e}")

    return render_template('compare.html')

if __name__ == '__main__':
    app.run(debug=True, port=5001)
