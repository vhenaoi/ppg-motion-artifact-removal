"""
PPG Signal Processing GUI Application
===================================
Desktop GUI for Motion Artifact Removal in PPG Signals using Tkinter.
This application provides an intuitive interface for preprocessing, filtering,
and motion artifact removal in PPG signals using FIR filtering, cICA, and LMS.

Features:
- File upload and parsing
- Parameter configuration with help tooltips
- Signal visualization with interactive selection
- Validation window for performance evaluation
- Export functionality for processed signals
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
import threading
from scipy.signal import filtfilt, lfilter, freqz
import multiprocessing
import functools


# Import all functions from utils.py as the original script does
from utils import *

class PPGProcessingApp:
    """
    Main GUI application class for PPG signal processing.
    Provides a comprehensive interface for signal processing pipeline.
    """
    
    def __init__(self, root):
        """
        Initialize the main application window and setup the GUI components.
        
        Parameters
        ----------
        root : tk.Tk
            Main window root object
        """
        self.root = root
        self.root.title("PPG Signal Processing - Motion Artifact Removal")
        self.root.geometry("1200x800")
        
        # Initialize data containers
        self.signal_data = None
        self.processed_data = None
        self.reference_signal = None
        self.cica_clean_ppg = None
        self.recovered_signals = {}
        self.ma_noise = None
        self.color_dict = {}
        self.mc_runs_var = tk.IntVar(value=10) 
        self.s_db=tk.IntVar(value=-10)
        self.sp_db=tk.IntVar(value=10)
        self.st_db=tk.IntVar(value=1) # Monte Carlo runs variable

        # Multiprocessing configuration
        self.max_workers = tk.IntVar(value=max(1, multiprocessing.cpu_count() - 1))
        
        # Default processing parameters
        self.params = {
            'fs': tk.DoubleVar(value=200.0),
            'segment_duration_sec': tk.IntVar(value=60),
            'segments': tk.IntVar(value=1),
            'ppg_passband': tk.DoubleVar(value=4.0),
            'desid_stop_at': tk.DoubleVar(value=8.0),
            'numtaps': tk.IntVar(value=401),
            'use_zero_phase': tk.BooleanVar(value=True),
            'invert_signal': tk.BooleanVar(value=False),
            'pulse_width_frac': tk.DoubleVar(value=0.25),
            'segment_mode': tk.BooleanVar(value=True),
            'nfft': tk.IntVar(value=32768)
        }
        
        # Parameter help text
        self.param_help = {
            'fs': 'Sampling frequency in Hz. The rate at which the signal was recorded.',
            'segment_duration_sec': 'Duration of each processing segment in seconds.',
            'segments': 'Number of segments to process from the beginning of the signal.',
            'ppg_passband': 'Upper frequency limit for PPG signal in Hz (typical: 4 Hz).',
            'desid_stop_at': 'Frequency where filter should achieve -20dB attenuation.',
            'numtaps': 'Number of FIR filter coefficients. Higher = better filtering, slower processing.',
            'use_zero_phase': 'Use zero-phase filtering (filtfilt) vs causal filtering (lfilter).',
            'invert_signal': 'Invert signal polarity if needed for correct processing.',
            'pulse_width_frac': 'Pulse width as fraction of estimated period (0.25 = 25%).',
            'segment_mode': 'Process signal in segments vs all at once.',
            'nfft': 'Number of FFT points for frequency domain analysis.',
            'max_workers': 'Number of parallel worker processes (recommended: CPU cores - 1).'
        }
        
        self.setup_gui()
        
    def setup_gui(self):
        """Create and configure all GUI components using frames and tabs."""
        # Create main notebook for tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Create tabs
        self.preprocessing_frame = ttk.Frame(self.notebook)
        self.visualization_frame = ttk.Frame(self.notebook)
        self.validation_frame = ttk.Frame(self.notebook)
        
        self.notebook.add(self.preprocessing_frame, text='Preprocessing')
        self.notebook.add(self.visualization_frame, text='Visualization')
        self.notebook.add(self.validation_frame, text='Validation')
        
        self.setup_preprocessing_tab()
        self.setup_visualization_tab()
        self.setup_validation_tab()
        
    def setup_preprocessing_tab(self):
        """Setup the preprocessing tab with file upload, parameters, and processing controls."""
        main_frame = ttk.Frame(self.preprocessing_frame)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # File upload section
        file_frame = ttk.LabelFrame(main_frame, text="Signal File", padding="10")
        file_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Button(file_frame, text="Upload Signal File", 
                  command=self.upload_file).pack(side='left', padx=(0, 10))
        
        self.file_label = ttk.Label(file_frame, text="No file selected")
        self.file_label.pack(side='left')
        # Frame contenedor para parámetros y log
        params_log_frame = ttk.Frame(main_frame)
        params_log_frame.pack(fill='both', expand=True, pady=(0, 10))

        # Parameters section
        #params_frame = ttk.LabelFrame(main_frame, text="Processing Parameters", padding="10")
        #params_frame.pack(fill='both', expand=True, pady=(0, 10))
        params_frame = ttk.LabelFrame(params_log_frame, text="Processing Parameters", padding="10")
        params_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))
        
        # Create scrollable frame for parameters
        canvas = tk.Canvas(params_frame)
        scrollbar = ttk.Scrollbar(params_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        self.create_parameter_controls(scrollable_frame)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Control buttons
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Button(control_frame, text="Run Processing", 
                  command=self.run_processing).pack(side='left', padx=(0, 10))
        
        ttk.Button(control_frame, text="Export Filtered Signal", 
                  command=self.export_results).pack(side='left')
        
        # Log display
        #log_frame = ttk.LabelFrame(main_frame, text="Processing Log", padding="10")
        #log_frame.pack(fill='both', expand=True)
        log_frame = ttk.LabelFrame(params_log_frame, text="Processing Log", padding="10")
        log_frame.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=8, width=80)
        self.log_text.pack(fill='both', expand=True)
        
    def create_parameter_controls(self, parent):
        """Create parameter input controls with help buttons."""
        row = 0
        
        # Numeric parameters
        numeric_params = [
            ('fs', 'Sampling Frequency (Hz)'),
            ('segment_duration_sec', 'Segment Duration (sec)'),
            ('segments', 'Number of Segments'),
            ('ppg_passband', 'PPG Passband (Hz)'),
            ('desid_stop_at', 'Filter Stop Frequency (Hz)'),
            ('numtaps', 'FIR Filter Taps'),
            ('pulse_width_frac', 'Pulse Width Fraction'),
            ('nfft', 'FFT Points')
        ]
        
        for param_name, display_name in numeric_params:
            self.create_param_row(parent, param_name, display_name, row)
            row += 1
            
        # Boolean parameters
        bool_params = [
            ('use_zero_phase', 'Use Zero-Phase Filtering'),
            ('invert_signal', 'Invert Signal'),
            ('segment_mode', 'Segment Mode')
        ]
        
        for param_name, display_name in bool_params:
            self.create_bool_param_row(parent, param_name, display_name, row)
            row += 1
            
        # Multiprocessing parameter
        self.create_param_row(parent, 'max_workers', 'Max Worker Processes', row)
        row += 1
            
    def create_param_row(self, parent, param_name, display_name, row):
        """Create a row for numeric parameter input with help button."""
        ttk.Label(parent, text=display_name + ":").grid(row=row, column=0, sticky='w', padx=(0, 10))
        
        if param_name == 'max_workers':
            entry = ttk.Entry(parent, textvariable=self.max_workers, width=15)
        else:
            entry = ttk.Entry(parent, textvariable=self.params[param_name], width=15)
        entry.grid(row=row, column=1, padx=(0, 10))
        
        help_btn = ttk.Button(parent, text="?", width=3,
                             command=lambda p=param_name: self.show_help(p))
        help_btn.grid(row=row, column=2)
        
    def create_bool_param_row(self, parent, param_name, display_name, row):
        """Create a row for boolean parameter input with help button."""
        check = ttk.Checkbutton(parent, text=display_name, variable=self.params[param_name])
        check.grid(row=row, column=0, columnspan=2, sticky='w', padx=(0, 10))
        
        help_btn = ttk.Button(parent, text="?", width=3,
                             command=lambda p=param_name: self.show_help(p))
        help_btn.grid(row=row, column=2)
        
    def show_help(self, param_name):
        """Display help information for a parameter."""
        help_text = self.param_help.get(param_name, "No help available for this parameter.")
        messagebox.showinfo(f"Help: {param_name}", help_text)
        
    def setup_visualization_tab(self):
        """Setup the visualization tab with signal selection and plotting."""
        viz_frame = ttk.Frame(self.visualization_frame)
        viz_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Signal selection panel
        selection_frame = ttk.LabelFrame(viz_frame, text="Signal Selection", padding="10")
        selection_frame.pack(side='left', fill='y', padx=(0, 10))
        
        self.signal_vars = {}
        self.signal_checkboxes = {}
        
        # Define signal options with descriptions for tooltips
        self.signal_options = [
            ('raw_distal', 'Raw distal PPG signal'),
            ('raw_proximal', 'Raw proximal PPG signal'),
            ('filtered_distal', 'Filtered distal PPG signal'),
            ('filtered_proximal', 'Filtered proximal PPG signal'),
            ('reference_signal', 'Generated reference pulse train'),
            ('cica_clean_ppg', 'cICA extracted clean component'),
            ('recovered_distal', 'LMS recovered distal signal'),
            ('recovered_proximal', 'LMS recovered proximal signal'),
            ('ma_noise', 'Extracted motion artifact')
        ]
        
        for signal_name, description in self.signal_options:
            var = tk.BooleanVar()
            self.signal_vars[signal_name] = var
            
            cb = ttk.Checkbutton(selection_frame, text=signal_name.replace('_', ' ').title(),
                               variable=var, command=self.update_plot)
            cb.pack(anchor='w', pady=2)
            self.signal_checkboxes[signal_name] = cb
            
            # Add tooltip
            self.create_tooltip(cb, description)
            
        # Plot update button
        ttk.Button(selection_frame, text="Update Plot", 
                  command=self.update_plot).pack(pady=(10, 0))
        
        # Plotting area
        plot_frame = ttk.Frame(viz_frame)
        plot_frame.pack(side='right', fill='both', expand=True)
        
        self.fig = Figure(figsize=(10, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Navigation toolbar for zoom/pan
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        
    def setup_validation_tab(self):
        """Setup the validation tab for Monte Carlo performance evaluation."""
        val_frame = ttk.Frame(self.validation_frame)
        val_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Instructions
        instructions = ttk.Label(
            val_frame, 
            text="Run Monte Carlo validation to evaluate algorithm performance across different SNR levels.\n"
                 "                  Wait until the green bar has finished before interacting.                "
        )
        instructions.pack(pady=(0, 10))
        
        # Control buttons and Monte Carlo settings
        control_frame = ttk.Frame(val_frame)
        control_frame.pack(fill='x', pady=(0, 10))
        
        button_subframe = ttk.Frame(control_frame)
        button_subframe.pack(side='left')
        
        ttk.Button(button_subframe, text="Show Validation Results", 
                  command=self.show_validation).pack(side='left', padx=(0, 10))
        
        ttk.Button(button_subframe, text="Save Validation Plot", 
                  command=self.save_validation_plot).pack(side='left')
        
        # Monte Carlo runs setting
        mc_frame = ttk.Frame(control_frame)
        mc_frame.pack(side='right')
        
        ttk.Label(mc_frame, text="Monte Carlo Runs:").pack(side='left', padx=(0, 5))
        ttk.Entry(mc_frame, textvariable=self.mc_runs_var, width=10).pack(side='left', padx=5)
        ttk.Label(mc_frame, text="Start:").pack(side='left', padx=(0, 5))
        ttk.Entry(mc_frame, textvariable=self.s_db, width=10).pack(side='left', padx=5)
        ttk.Label(mc_frame, text="End:").pack(side='left', padx=(0, 5))
        ttk.Entry(mc_frame, textvariable=self.sp_db, width=10).pack(side='left', padx=5)
        ttk.Label(mc_frame, text="Steps:").pack(side='left', padx=(0, 5))
        ttk.Entry(mc_frame, textvariable=self.st_db, width=10).pack(side='left', padx=5)

        # CPU usage info
        cpu_frame = ttk.Frame(control_frame)
        cpu_frame.pack(side='right', padx=(20, 0))
        
        ttk.Label(cpu_frame, text=f"CPU Cores: {multiprocessing.cpu_count()}").pack(side='left', padx=(0, 5))
        ttk.Label(cpu_frame, text="Workers:").pack(side='left', padx=(0, 5))
        ttk.Entry(cpu_frame, textvariable=self.max_workers, width=5).pack(side='left')
        
        # Progress section
        progress_frame = ttk.LabelFrame(val_frame, text="Validation Progress", padding="10")
        progress_frame.pack(fill='x', pady=(0, 10))
        
        # Progress bar
        self.validation_progress = ttk.Progressbar(progress_frame, mode='determinate')
        self.validation_progress.pack(fill='x', pady=(0, 5))
        
        # Progress label
        self.progress_label = ttk.Label(progress_frame, text="Ready to run validation")
        self.progress_label.pack()
        
        # Terminal messages area
        terminal_frame = ttk.LabelFrame(progress_frame, text="Validation Messages", padding="5")
        terminal_frame.pack(fill='x', pady=(10, 0))
        
        self.validation_log = scrolledtext.ScrolledText(terminal_frame, height=4, width=80)
        self.validation_log.pack(fill='x')
        
        
        # Validation plot area
        self.val_fig = Figure(figsize=(12, 6))
        self.val_canvas = FigureCanvasTkAgg(self.val_fig, val_frame)
        self.val_canvas.get_tk_widget().pack(fill='both', expand=True)
        
        val_toolbar = NavigationToolbar2Tk(self.val_canvas, val_frame)
        val_toolbar.update()
        
    def create_tooltip(self, widget, text):
        """Create a tooltip for a widget."""
        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
            label = ttk.Label(tooltip, text=text, background="lightyellow", 
                            relief="solid", borderwidth=1, wraplength=300)
            label.pack()
            widget.tooltip = tooltip
            
        def on_leave(event):
            if hasattr(widget, 'tooltip'):
                widget.tooltip.destroy()
                del widget.tooltip
                
        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)
        
    def log_message(self, message):
        """Add a message to the processing log."""
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()
    
    def _load_file_async(self, file_path):
        try:
            # Parse the file using the same method as original script
            self.signal_data = pd.read_csv(
                file_path,
                sep=r"\s+",
                header=0,
                converters={
                    0: lambda x: float(x.replace("−", "")),
                    1: lambda x: float(x.replace("−", "")),
                },
            )
            
            # Update file label
            filename = file_path.split('/')[-1]
            self.file_label.config(text=f"Loaded: {filename} ({len(self.signal_data)} samples)")
            
            self.log_message(f"Successfully loaded file: {filename}")
            self.log_message(f"Signal shape: {self.signal_data.shape}")
            self.log_message(f"Channels: {list(self.signal_data.columns)}")
            self.log_message(f"Columns: {self.signal_data.head()}")
            
            # Setup color dictionary for self.channels
            self.channels = list(self.signal_data.columns)
            if len(self.channels) >= 2:
                self.color_dict = {
                    self.channels[0]: "tab:red",
                    "recovered_distal": "tab:red",
                    self.channels[1]: "tab:blue", 
                    "recovered_proximal": "tab:blue",
                    "cica_clean_ppg": "black",
                    "reference_signal": "black",
                    "ma_noise": "black",
                }
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file:\n{str(e)}")
            self.log_message(f"Error loading file: {str(e)}")
            self.root.config(cursor="")  
        self.root.config(cursor="")  

    def upload_file(self):
        """Handle file upload and parsing."""
        file_path = filedialog.askopenfilename(
            title="Select Signal File",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if file_path:
            load_thread = threading.Thread(target=self._load_file_async, args=(file_path,))
            load_thread.daemon = True
            load_thread.start()
            self.file_label.config(text="Loading file...")
            self.root.config(cursor="wait")
                
    def run_processing(self):
        """Execute the signal processing pipeline in a separate thread."""
        if self.signal_data is None:
            messagebox.showwarning("Warning", "Please upload a signal file first.")
            return
            
        # Run processing in separate thread to prevent GUI freezing
        processing_thread = threading.Thread(target=self._process_signals_parallel)
        processing_thread.daemon = True
        processing_thread.start()
        
    def _process_signals_parallel(self):
        """Internal method to run the complete signal processing pipeline."""
        try:
            self.log_message("Starting signal processing...")
            
            # Get parameter values
            fs = self.params['fs'].get()
            segment_duration_sec = self.params['segment_duration_sec'].get()
            n_segments = self.params['segments'].get()
            ppg_passband = self.params['ppg_passband'].get()
            desid_stop_at = self.params['desid_stop_at'].get()
            numtaps = self.params['numtaps'].get()
            use_zero_phase = self.params['use_zero_phase'].get()
            invert_signal = self.params['invert_signal'].get()
            pulse_width_frac = self.params['pulse_width_frac'].get()
            segment_mode = self.params['segment_mode'].get()
            max_workers = self.max_workers.get()

            self.log_message(f"Using {max_workers} worker processes")
            
            # Prepare signal data
            signal = self.signal_data.copy()
              # Keep a copy of original signal for visualization
            
            segment_samples = int(segment_duration_sec * fs)
            signal = signal.iloc[:n_segments * segment_samples]
            self.signal_select = signal.copy()

            self.log_message(f"Requested segments: {n_segments}")
            self.log_message(f"Signal length before cropping: {len(signal)} samples")
            
            # Invert signal polarity if required
            if invert_signal:
                signal = -signal
                
            self.log_message(f"Processing {len(signal)} samples at {fs} Hz...")
            
            # Get self.channels
            self.channels = list(signal.columns)
            if len(self.channels) < 2:
                raise ValueError("Signal must have at least 2 self.channels (distal and proximal)")
                
            # Signal segmentation setup
            n_samples = len(signal)
            segment_len = int(round(fs * segment_duration_sec))
            self.log_message(f"Segment length: {segment_len} samples ({segment_duration_sec} s)")
            
            # Filtering preparation
            self.log_message("Designing filters...")
            
            # DC removal filter design
            b_ip, a_ip = DCremoval(fs)
            
            # FIR low-pass filter design
            taps = design_hamming_fir(fs, numtaps, ppg_passband, desid_stop_at)
            w, h = freqz(taps, worN=4096, fs=fs)
            mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
            atten_at_stop = np.interp(desid_stop_at, w, mag_db)
            desired_attn_db = -20.0
            
            if atten_at_stop > desired_attn_db:
                self.log_message("Insufficient attenuation. Increasing numtaps to meet specification...")
                while atten_at_stop > desired_attn_db and numtaps < 2001:
                    numtaps += 100
                    taps = design_hamming_fir(fs, numtaps, ppg_passband, desid_stop_at)
                    w, h = freqz(taps, worN=4096, fs=fs)
                    mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
                    atten_at_stop = np.interp(desid_stop_at, w, mag_db)
                    
                self.log_message(f"Final FIR taps: {len(taps)} -- Attenuation at {desid_stop_at} Hz: {atten_at_stop:.1f} dB")
           
            # Filtering: Segment-wise Processing
            self.log_message("Starting segment-wise filtering...")
            
            filted_arr = np.zeros_like(signal.values, dtype=float)
            col_indices = {col: i for i, col in enumerate(signal.columns)}
            
            padlen_est = 3 * (max(len(taps), len(a_ip), len(b_ip)) - 1)
            
            for col in self.channels:
                col_idx = col_indices[col]
                x_full = signal[col].values.astype(float)
                y_full = np.zeros_like(x_full)
                self.log_message(f"Processing channel: {col} ({len(x_full)} samples)")
                
                segment_args = []
                for seg in range(n_segments):
                    start = seg * segment_len
                    stop = min(start + segment_len, n_samples)
                    x_seg = x_full[start:stop]
                    
                    if x_seg.size > 0:
                        args = (x_seg, seg, b_ip, a_ip, taps, use_zero_phase, padlen_est)
                        segment_args.append(args)
                
                # Process segments in parallel
                if len(segment_args) > 1 and max_workers > 1:
                    try:
                        ctx = multiprocessing.get_context('spawn')
                        with ctx.Pool(processes=max_workers) as pool:
                            results = pool.map(process_segment_parallel, segment_args)
                        
                        # Reconstruct the full signal from parallel results
                        y_full = np.zeros_like(x_full)
                        for seg_idx, y_seg in results:
                            if y_seg is not None:
                                start = seg_idx * segment_len
                                stop = min(start + segment_len, n_samples)
                                y_full[start:stop] = y_seg
                        
                        self.log_message(f"  Channel {col}: processed {len(results)} segments in parallel")
                        
                    except Exception as e:
                        self.log_message(f"Parallel processing failed for {col}, falling back to sequential: {str(e)}")
                        # Fallback to sequential processing
                        y_full = self._process_channel_sequential(x_full, segment_len, n_segments, 
                                                                b_ip, a_ip, taps, use_zero_phase, padlen_est)
                else:
                    # Sequential processing for single segment or single worker
                    y_full = self._process_channel_sequential(x_full, segment_len, n_segments, 
                                                            b_ip, a_ip, taps, use_zero_phase, padlen_est)
                    
                        
                filted_arr[:, col_idx] = y_full
                
            # Create filtered DataFrame
            self.processed_data = pd.DataFrame(filted_arr, columns=signal.columns, index=signal.index)
            
            # Step 1: Generate Reference Signal
            self.log_message("Generating reference signal...")
            p_signal = self.processed_data[self.channels[0]].values
            self.reference_signal, period_samples = generate_reference_from_signal(
                p_signal, fs,
                min_freq=0.5, max_freq=4.0,
                pulse_width_frac=pulse_width_frac,
                segment_mode=segment_mode,
                segment_len_sec=60,
            )
            self.log_message(f"Reference signal generated. Period: {period_samples} samples")
            
            # Step 2: Apply cICA
            self.log_message("Applying cICA for motion artifact removal...")
            self.cica_clean_ppg, w_vector = cica_ppg_separation(
                self.processed_data[self.channels[0]].values,
                self.processed_data[self.channels[1]].values,
                self.reference_signal,
            )
            self.log_message(f"cICA completed. Component length: {len(self.cica_clean_ppg)}")
            
            # Step 3: Apply LMS Adaptive Filter
            self.log_message("Applying LMS adaptive filters...")
            
            if max_workers > 1 and len(self.channels) > 1:
                # Parallel LMS processing
                lms_args = [
                    (self.cica_clean_ppg, self.processed_data[self.channels[0]].values, 'distal'),
                    (self.cica_clean_ppg, self.processed_data[self.channels[1]].values, 'proximal')
                ]
                
                try:
                    ctx = multiprocessing.get_context('spawn')
                    with ctx.Pool(processes=min(max_workers, 2)) as pool:
                        lms_results = pool.map(self._process_lms_parallel, lms_args)
                    
                    self.recovered_signals = {
                        f'recovered_{result[1]}': result[0] for result in lms_results if result[0] is not None
                    }
                    self.log_message("LMS processing completed in parallel")
                    
                except Exception as e:
                    self.log_message(f"Parallel LMS failed, using sequential: {str(e)}")
                    # Fallback to sequential
                    recovered_distal, _, _, _, _, _ = lms_adaptive_filter(
                        self.cica_clean_ppg, self.processed_data[self.channels[0]].values)
                    recovered_proximal, _, _, _, _, _ = lms_adaptive_filter(
                        self.cica_clean_ppg, self.processed_data[self.channels[1]].values)
                    
                    self.recovered_signals = {
                        'recovered_distal': recovered_distal,
                        'recovered_proximal': recovered_proximal
                    }
            else:
                # Sequential LMS processing
                recovered_distal, _, _, _, _, _ = lms_adaptive_filter(
                    self.cica_clean_ppg, self.processed_data[self.channels[0]].values)
                recovered_proximal, _, _, _, _, _ = lms_adaptive_filter(
                    self.cica_clean_ppg, self.processed_data[self.channels[1]].values)
                    
                self.recovered_signals = {
                    'recovered_distal': recovered_distal,
                    'recovered_proximal': recovered_proximal
                }
            
            # Step 4: Extract Motion Artifact
            self.ma_noise = extract_motion_artifact(
                self.processed_data[self.channels[0]].values, 
                self.recovered_signals['recovered_distal'])
                
            self.log_message("Signal processing completed successfully!")
            
            # Enable checkboxes
            for cb in self.signal_checkboxes.values():
                cb.config(state='normal')
                
            # Switch to visualization tab
            self.notebook.select(self.visualization_frame)

            self.processed_data = pd.DataFrame({
                                self.channels[0]: self.recovered_signals['recovered_distal'],
                                self.channels[1]: self.recovered_signals['recovered_proximal']
                            }, columns=signal.columns, index=signal.index)  
        except Exception as e:
            self.log_message(f"Error during processing: {str(e)}")
            messagebox.showerror("Processing Error", f"An error occurred during processing:\n{str(e)}")

    def _process_channel_sequential(self, x_full, segment_len, n_segments, b_ip, a_ip, taps, use_zero_phase, padlen_est):
        """Fallback sequential processing for a single channel."""
        y_full = np.zeros_like(x_full)
        n_samples = len(x_full)
        
        for seg in range(n_segments):
            start = seg * segment_len
            stop = min(start + segment_len, n_samples)
            x_seg = x_full[start:stop]
            
            if x_seg.size == 0:
                continue
                
            # Decide filtering mode
            use_filtfilt_for_segment = use_zero_phase and (len(x_seg) > padlen_est)
            
            # Step 1: DC removal
            if use_filtfilt_for_segment:
                try:
                    x_dc = filtfilt(b_ip, a_ip, x_seg, method="pad")
                except Exception:
                    x_dc = lfilter(b_ip, a_ip, x_seg)
            else:
                x_dc = lfilter(b_ip, a_ip, x_seg)
                
            # Step 2: FIR low-pass filtering
            if use_filtfilt_for_segment:
                try:
                    y_seg = filtfilt(taps, [1.0], x_dc, method="pad")
                except Exception:
                    y_seg = lfilter(taps, [1.0], x_dc)
            else:
                y_seg = lfilter(taps, [1.0], x_dc)
                
            y_full[start:stop] = y_seg
            
        return y_full
    
    def _process_lms_parallel(self, args):
        """Process LMS adaptive filter in parallel."""
        try:
            cica_comp, channel_data, channel_name = args
            recovered, _, _, _, _, _ = lms_adaptive_filter(cica_comp, channel_data)
            return recovered, channel_name
        except Exception as e:
            return None, channel_name
            
    def update_plot(self):
        """Update the signal visualization based on selected checkboxes."""
        if self.processed_data is None:
            return
            
        self.fig.clear()
        
        # Get selected signals
        selected_signals = []
        signal_data = {}
        
        self.channels = list(self.signal_data.columns)
        
        # Prepare signal data dictionary
        if self.signal_vars['raw_distal'].get():
            selected_signals.append(f"raw {self.channels[0]}")
            signal_data[f"raw {self.channels[0]}"] = self.signal_select[self.channels[0]].values
            
        if self.signal_vars['raw_proximal'].get():
            selected_signals.append(f"raw {self.channels[1]}")
            signal_data[f"raw {self.channels[1]}"] = self.signal_select[self.channels[1]].values
            
        if self.signal_vars['filtered_distal'].get():
            selected_signals.append(f"filtered {self.channels[0]}")
            signal_data[f"filtered {self.channels[0]}"] = self.processed_data[self.channels[0]].values
            
        if self.signal_vars['filtered_proximal'].get():
            selected_signals.append(f"filtered {self.channels[1]}")
            signal_data[f"filtered {self.channels[1]}"] = self.processed_data[self.channels[1]].values
            
        if self.signal_vars['reference_signal'].get() and self.reference_signal is not None:
            selected_signals.append("reference_signal")
            signal_data["reference_signal"] = self.reference_signal
            
        if self.signal_vars['cica_clean_ppg'].get() and self.cica_clean_ppg is not None:
            selected_signals.append("cica_clean_ppg")
            signal_data["cica_clean_ppg"] = self.cica_clean_ppg
            
        if self.signal_vars['recovered_distal'].get() and 'recovered_distal' in self.recovered_signals:
            selected_signals.append("recovered_distal")
            signal_data["recovered_distal"] = self.recovered_signals['recovered_distal']
            
        if self.signal_vars['recovered_proximal'].get() and 'recovered_proximal' in self.recovered_signals:
            selected_signals.append("recovered_proximal")  
            signal_data["recovered_proximal"] = self.recovered_signals['recovered_proximal']
            
        if self.signal_vars['ma_noise'].get() and self.ma_noise is not None:
            selected_signals.append("ma_noise")
            signal_data["ma_noise"] = self.ma_noise
            
        if not selected_signals:
            self.fig.clear()
            self.canvas.draw()
            return
            
        # Create time vector
        fs = self.params['fs'].get()
        Nvis = len(self.signal_data)
        time = np.arange(Nvis) / fs
        
        # Plot selected signals
        n_signals = len(selected_signals)
        
        for i, signal_name in enumerate(selected_signals):
            ax = self.fig.add_subplot(n_signals, 1, i + 1)
            
            if signal_name in signal_data:
                data = signal_data[signal_name][:Nvis]
                color = self.color_dict.get(signal_name.replace('filtered ', '').replace('raw ', ''), 'blue')
                ax.plot(time[:len(data)], data, color=color, alpha=0.8)
                ax.set_ylabel("Amplitude")
                ax.set_title(signal_name.replace('_', ' ').title())
                ax.grid(True, alpha=0.3)
                
        if n_signals > 0:
            self.fig.axes[-1].set_xlabel("Time (s)")
            
        self.fig.tight_layout()
        self.canvas.draw()
        
    def validation_log_message(self, message):
        """Add a message to the validation log."""
        self.validation_log.insert(tk.END, message + "\n")
        self.validation_log.see(tk.END)
        self.root.update_idletasks()
        
    def show_validation(self):
        """Display validation results using Monte Carlo simulation."""
        if self.processed_data is None or self.ma_noise is None:
            messagebox.showwarning("Warning", "Please run signal processing first.")
            return
            
        # Run validation in separate thread to prevent GUI freezing
        validation_thread = threading.Thread(target=self._run_validation_analysis_parallel)
        validation_thread.daemon = True
        validation_thread.start()
        
    def _run_validation_analysis_parallel(self):
        """Internal method to run Monte Carlo validation with progress tracking."""
        try:
            # Clear previous log
            self.validation_log.delete(1.0, tk.END)
            self.validation_log_message("Starting Monte Carlo validation...")
            
            # Reset progress bar
            self.validation_progress['value'] = 0
            self.progress_label.config(text="Initializing validation...")
            
            self.channels = list(self.signal_data.columns)
            clean_ch1 = self.processed_data[self.channels[0]].values
            clean_ch2 = self.processed_data[self.channels[1]].values
            
            # Get number of Monte Carlo runs
            n_monte_carlo = self.mc_runs_var.get()
            n_s_db = self.s_db.get()
            n_sp_db = self.sp_db.get()
            n_st_db = self.st_db.get()
            max_workers = self.max_workers.get()
            fs = self.params['fs'].get()
            
            self.validation_log_message(f"Running {n_monte_carlo} Monte Carlo simulations...")
            self.validation_log_message(f"Running from {n_s_db} to {n_sp_db} with step {n_st_db} ...")
            
            # Run parallel Monte Carlo validation
            self._run_monte_carlo_parallel(clean_ch1, clean_ch2, n_monte_carlo, n_s_db, n_sp_db, n_st_db, fs, max_workers)
            
            self.validation_log_message("Validation completed successfully!")
            self.progress_label.config(text="Validation completed")
            
            # Switch to validation tab
            self.notebook.select(self.validation_frame)
            
        except Exception as e:
            self.validation_log_message(f"Error during validation: {str(e)}")
            self.progress_label.config(text="Validation failed")
            messagebox.showerror("Validation Error", f"An error occurred during validation:\n{str(e)}")
            
    def _run_monte_carlo_parallel(self, clean_ch1, clean_ch2, n_monte_carlo, s_db, sp_db, st_db, fs, max_workers):
        """Run Monte Carlo analysis with parallel processing."""
        snr_range = np.arange(s_db, sp_db + 1, st_db)
        
        # Initialize results storage
        methods = ['cica', 'fft', 'maf', 'none']
        results_ch1 = {m: [] for m in methods}
        results_ch2 = {m: [] for m in methods}
        perf_bound_ch1 = []
        perf_bound_ch2 = []
        
        total_runs = len(snr_range) * n_monte_carlo
        completed_runs = 0
        
        self.validation_log_message(f"Processing {len(snr_range)} SNR levels with {n_monte_carlo} runs each...")
        
        for snr_idx, snr_db in enumerate(snr_range):
            self.validation_log_message(f"\nProcessing SNR = {snr_db} dB with parallel execution...")
            self.progress_label.config(text=f"Processing SNR {snr_db} dB ({snr_idx+1}/{len(snr_range)})")
            
            # Prepare arguments for parallel Monte Carlo runs
            mc_args = []
            
            for run in range(n_monte_carlo):
                args = (run, clean_ch1, clean_ch2, self.ma_noise, self.reference_signal, snr_db, fs, n_monte_carlo)
                mc_args.append(args)
            
            # Execute Monte Carlo runs in parallel
            try:
                ctx = multiprocessing.get_context('spawn')
                with ctx.Pool(processes=max_workers) as pool:
                    # Use imap_unordered for better progress tracking
                    results = []
                    for i, result in enumerate(pool.imap_unordered(monte_carlo_run_parallel, mc_args)):
                        results.append(result)
                        completed_runs += 1
                        
                        # Update progress periodically
                        if i % max(1, n_monte_carlo // 10) == 0:
                            progress = (completed_runs / total_runs) * 100
                            self.validation_progress['value'] = progress
                            self.validation_log_message(f"  Completed {i+1}/{n_monte_carlo} runs for SNR {snr_db} dB")
                            self.root.update_idletasks()
                
                # Process results for this SNR level
                valid_results = [r for r in results if 'error' not in r]
                
                if valid_results:
                    # Aggregate results by method
                    for method in methods:
                        ch1_values = [r[f'{method}_ch1'] for r in valid_results if not np.isnan(r[f'{method}_ch1'])]
                        ch2_values = [r[f'{method}_ch2'] for r in valid_results if not np.isnan(r[f'{method}_ch2'])]
                        
                        results_ch1[method].append(np.mean(ch1_values) if ch1_values else np.nan)
                        results_ch2[method].append(np.mean(ch2_values) if ch2_values else np.nan)
                    
                    # Performance bound (best cICA result)
                    cica_ch1_values = [r['cica_ch1_best'] for r in valid_results if not np.isnan(r['cica_ch1_best'])]
                    cica_ch2_values = [r['cica_ch2_best'] for r in valid_results if not np.isnan(r['cica_ch2_best'])]
                    
                    perf_bound_ch1.append(np.mean(cica_ch1_values) if cica_ch1_values else np.nan)
                    perf_bound_ch2.append(np.mean(cica_ch2_values) if cica_ch2_values else np.nan)
                    
                    self.validation_log_message(f"SNR {snr_db} dB completed - cICA mean RRMSE: ch1={results_ch1['cica'][-1]:.3f}, ch2={results_ch2['cica'][-1]:.3f}")
                else:
                    # All runs failed for this SNR
                    for method in methods:
                        results_ch1[method].append(np.nan)
                        results_ch2[method].append(np.nan)
                    perf_bound_ch1.append(np.nan)
                    perf_bound_ch2.append(np.nan)
                    self.validation_log_message(f"All runs failed for SNR {snr_db} dB")
                    
            except Exception as e:
                self.validation_log_message(f"Parallel processing failed for SNR {snr_db} dB: {str(e)}")
                # Add NaN values for failed SNR level
                for method in methods:
                    results_ch1[method].append(np.nan)
                    results_ch2[method].append(np.nan)
                perf_bound_ch1.append(np.nan)
                perf_bound_ch2.append(np.nan)
        
        # Plot results
        self._plot_validation_results(snr_range, results_ch1, results_ch2, perf_bound_ch1, perf_bound_ch2)
        
    def _plot_validation_results(self, snr_range, results_ch1, results_ch2, perf_bound_ch1, perf_bound_ch2):
            """Plot the validation results in the GUI."""
            self.val_fig.clear()
            
            snr_arr = np.asarray(snr_range)
            ax1 = self.val_fig.add_subplot(1, 2, 1)
            ax2 = self.val_fig.add_subplot(1, 2, 2)
            
            styles = {
                'cica': {'color': 'purple', 'marker': '*', 'label': 'cICA-LMS'},
                'fft': {'color': 'red', 'marker': 'o', 'label': 'FFT-LMS'},
                'maf': {'color': 'green', 'marker': '^', 'label': 'MAF'},
                'none': {'color': 'black', 'marker': 's', 'label': 'No Processing'}
            }
            
            # Plot channel 1
            for method in ['cica', 'fft', 'maf', 'none']:
                valid_indices = ~np.isnan(results_ch1[method])
                if np.any(valid_indices):
                    ax1.plot(snr_arr[valid_indices], np.array(results_ch1[method])[valid_indices],
                            marker=styles[method]['marker'],
                            color=styles[method]['color'], 
                            label=styles[method]['label'])
            
            valid_bound_indices = ~np.isnan(perf_bound_ch1)
            if np.any(valid_bound_indices):
                ax1.plot(snr_arr[valid_bound_indices], np.array(perf_bound_ch1)[valid_bound_indices], 
                        '-', color='blue', linewidth=2, label='cICA-LMS Performance Bound')
            
            ax1.set_xlabel('SNR [dB]')
            ax1.set_ylabel('RRMSE [%]')
            ax1.set_title(f"(a) {self.channels[0].replace('_', ' ').title()}")
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=8)
            
            # Plot channel 2
            for method in ['cica', 'fft', 'maf', 'none']:
                valid_indices = ~np.isnan(results_ch2[method])
                if np.any(valid_indices):
                    ax2.plot(snr_arr[valid_indices], np.array(results_ch2[method])[valid_indices],
                            marker=styles[method]['marker'],
                            color=styles[method]['color'],
                            label=styles[method]['label'])
            
            valid_bound_indices = ~np.isnan(perf_bound_ch2)
            if np.any(valid_bound_indices):
                ax2.plot(snr_arr[valid_bound_indices], np.array(perf_bound_ch2)[valid_bound_indices], 
                        '-', color='blue', linewidth=2, label='cICA-LMS Performance Bound')
            
            ax2.set_xlabel('SNR [dB]')
            ax2.set_ylabel('RRMSE [%]')
            ax2.set_title(f"(b) {self.channels[1].replace('_', ' ').title()}")
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=8)
            
            self.val_fig.suptitle('Statistical Performance and cICA-LMS Performance Bound')
            self.val_fig.tight_layout()
            self.val_canvas.draw()
            
            self.validation_log_message("Parallel plotting completed!")
                
    def save_validation_plot(self):
        """Save the validation plot to a file."""
        if not hasattr(self, 'val_fig'):
            messagebox.showwarning("Warning", "Please run validation first.")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save Validation Plot",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.val_fig.savefig(file_path, dpi=300, bbox_inches='tight')
                self.log_message(f"Validation plot saved to: {file_path}")
                messagebox.showinfo("Success", f"Plot saved successfully to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save plot:\n{str(e)}")
                
    def export_results(self):
        """Export the filtered signal data to CSV."""
        if self.processed_data is None:
            messagebox.showwarning("Warning", "Please run signal processing first.")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Export Filtered Signal",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.processed_data.to_csv(file_path, index=False)
                self.log_message(f"Filtered signal exported to: {file_path}")
                messagebox.showinfo("Success", f"Signal exported successfully to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export signal:\n{str(e)}")

class ValidationWindow:
    """
    Separate window for detailed validation results and Monte Carlo analysis.
    Optimized with parallel processing capabilities.
    """
    
    def __init__(self, parent_app):
        """
        Initialize the validation window.
        
        Parameters
        ----------
        parent_app : PPGProcessingApp
            Reference to the main application
        """
        self.parent_app = parent_app
        self.window = tk.Toplevel(parent_app.root)
        self.window.title("Validation Results - Parallel Monte Carlo Analysis")
        self.window.geometry("1000x700")
        
        self.setup_validation_window()
        
    def setup_validation_window(self):
        """Setup the validation window interface."""
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Control frame
        control_frame = ttk.LabelFrame(main_frame, text="Parallel Validation Controls", padding="10")
        control_frame.pack(fill='x', pady=(0, 10))
        
        # Monte Carlo parameters
        ttk.Label(control_frame, text="Monte Carlo Runs:").grid(row=0, column=0, sticky='w', padx=(0, 5))
        self.mc_runs = tk.IntVar(value=100)
        ttk.Entry(control_frame, textvariable=self.mc_runs, width=10).grid(row=0, column=1, padx=(0, 10))

        ttk.Label(control_frame, text="s_db:").grid(row=0, column=2, sticky='w', padx=(0, 5))
        self.s_db = tk.IntVar(value=0)
        ttk.Entry(control_frame, textvariable=self.s_db, width=10).grid(row=0, column=3, padx=(0, 10))

        ttk.Label(control_frame, text="sp_db:").grid(row=0, column=4, sticky='w', padx=(0, 5))
        self.sp_db = tk.IntVar(value=0)
        ttk.Entry(control_frame, textvariable=self.sp_db, width=10).grid(row=0, column=5, padx=(0, 10))

        ttk.Label(control_frame, text="st_db:").grid(row=0, column=6, sticky='w', padx=(0, 5))
        self.st_db = tk.IntVar(value=0)
        ttk.Entry(control_frame, textvariable=self.st_db, width=10).grid(row=0, column=7, padx=(0, 10))
        
        # Worker processes setting
        ttk.Label(control_frame, text="Workers:").grid(row=1, column=0, sticky='w', padx=(0, 5))
        self.workers = tk.IntVar(value=max(1, multiprocessing.cpu_count() - 1))
        ttk.Entry(control_frame, textvariable=self.workers, width=10).grid(row=1, column=1, padx=(0, 10))
        
        ttk.Button(control_frame, text="Run Parallel Validation", 
                  command=self.run_validation).grid(row=0, column=8, padx=(10, 0))
        
        ttk.Button(control_frame, text="Save Plot", 
                  command=self.save_plot).grid(row=1, column=8, padx=(10, 0))
        
        # CPU info
        cpu_info = ttk.Label(control_frame, text=f"Available CPU cores: {multiprocessing.cpu_count()}")
        cpu_info.grid(row=1, column=2, columnspan=3, sticky='w', padx=(10, 0))
        
        # Results display
        self.val_fig = Figure(figsize=(12, 8))
        self.val_canvas = FigureCanvasTkAgg(self.val_fig, main_frame)
        self.val_canvas.get_tk_widget().pack(fill='both', expand=True)
        
        val_toolbar = NavigationToolbar2Tk(self.val_canvas, main_frame)
        val_toolbar.update()
        
    def run_validation(self):
        """Execute parallel Monte Carlo validation."""
        if self.parent_app.processed_data is None:
            messagebox.showwarning("Warning", "No processed data available. Please run processing first.")
            return
            
        try:
            self.channels = list(self.parent_app.signal_data.columns)
            clean_ch1 = self.parent_app.processed_data[self.channels[0]].values
            clean_ch2 = self.parent_app.processed_data[self.channels[1]].values
            
            # Use parallel validation from parent app
            self.parent_app._run_monte_carlo_parallel(
                clean_ch1, clean_ch2, self.parent_app.ma_noise, 
                self.parent_app.reference_signal,
                n_monte_carlo=self.mc_runs.get(),
                s_db=self.s_db.get(),
                sp_db=self.sp_db.get(),   
                st_db=self.st_db.get(),
                fs=self.parent_app.params['fs'].get(),
                max_workers=self.workers.get()
            )
            
            messagebox.showinfo("Success", "Parallel validation completed successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Validation failed:\n{str(e)}")
            
    def save_plot(self):
        """Save the validation plot."""
        file_path = filedialog.asksaveasfilename(
            title="Save Validation Plot",
            defaultextension=".png", 
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.val_fig.savefig(file_path, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Plot saved to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save plot:\n{str(e)}")


def optimize_batch_processing(data_list, processing_func, max_workers=None, chunk_size=None):
    """
    Optimize batch processing using multiprocessing.
    
    Parameters
    ----------
    data_list : list
        List of data items to process
    processing_func : function
        Function to apply to each data item
    max_workers : int, optional
        Maximum number of worker processes
    chunk_size : int, optional
        Size of chunks for processing
        
    Returns
    -------
    list
        List of processed results
    """
    if max_workers is None:
        max_workers = max(1, multiprocessing.cpu_count() - 1)
    
    if chunk_size is None:
        chunk_size = max(1, len(data_list) // (max_workers * 4))
    
    try:
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=max_workers) as pool:
            if len(data_list) > chunk_size:
                # Use chunked processing for large datasets
                results = pool.map(processing_func, data_list, chunksize=chunk_size)
            else:
                # Standard processing for smaller datasets
                results = pool.map(processing_func, data_list)
        return results
    except Exception as e:
        # Fallback to sequential processing
        print(f"Parallel processing failed, using sequential: {str(e)}")
        return [processing_func(item) for item in data_list]


def parallel_filter_channels(signal_data, filter_params, max_workers=None):
    """
    Apply filtering to multiple channels in parallel.
    
    Parameters
    ----------
    signal_data : pd.DataFrame
        Multi-channel signal data
    filter_params : dict
        Filter parameters including b_ip, a_ip, taps, etc.
    max_workers : int, optional
        Maximum number of worker processes
        
    Returns
    -------
    pd.DataFrame
        Filtered signal data
    """
    if max_workers is None:
        max_workers = max(1, multiprocessing.cpu_count() - 1)
    
    channels = list(signal_data.columns)
    
    # Prepare arguments for parallel processing
    channel_args = []
    for col in channels:
        args = (signal_data[col].values, col, filter_params)
        channel_args.append(args)
    
    try:
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=min(max_workers, len(channels))) as pool:
            results = pool.map(process_channel_parallel, channel_args)
        
        # Reconstruct DataFrame
        filtered_data = {}
        for channel_name, filtered_values in results:
            if filtered_values is not None:
                filtered_data[channel_name] = filtered_values
            else:
                # Fallback to original data if processing failed
                filtered_data[channel_name] = signal_data[channel_name].values
        
        return pd.DataFrame(filtered_data, index=signal_data.index)
        
    except Exception as e:
        print(f"Parallel channel processing failed: {str(e)}")
        # Fallback to sequential processing
        return signal_data


def process_channel_parallel(args):
    """
    Process a single channel with filtering in parallel.
    
    Parameters
    ----------
    args : tuple
        (channel_data, channel_name, filter_params)
        
    Returns
    -------
    tuple
        (channel_name, filtered_data)
    """
    try:
        channel_data, channel_name, filter_params = args
        
        # Extract filter parameters
        b_ip = filter_params['b_ip']
        a_ip = filter_params['a_ip']
        taps = filter_params['taps']
        use_zero_phase = filter_params['use_zero_phase']
        
        # Apply DC removal
        if use_zero_phase:
            try:
                x_dc = filtfilt(b_ip, a_ip, channel_data, method="pad")
            except Exception:
                x_dc = lfilter(b_ip, a_ip, channel_data)
        else:
            x_dc = lfilter(b_ip, a_ip, channel_data)
        
        # Apply FIR filtering
        if use_zero_phase:
            try:
                filtered_data = filtfilt(taps, [1.0], x_dc, method="pad")
            except Exception:
                filtered_data = lfilter(taps, [1.0], x_dc)
        else:
            filtered_data = lfilter(taps, [1.0], x_dc)
        
        return channel_name, filtered_data
        
    except Exception as e:
        return channel_name, None


def memory_efficient_processing(data, processing_func, chunk_size_mb=100):
    """
    Process large datasets in memory-efficient chunks.
    
    Parameters
    ----------
    data : np.ndarray
        Large data array to process
    processing_func : function
        Processing function to apply
    chunk_size_mb : int
        Maximum chunk size in megabytes
        
    Returns
    -------
    np.ndarray
        Processed data
    """
    # Calculate chunk size based on memory limit
    bytes_per_element = data.dtype.itemsize
    chunk_size_bytes = chunk_size_mb * 1024 * 1024
    chunk_size_elements = chunk_size_bytes // bytes_per_element
    
    if len(data) <= chunk_size_elements:
        return processing_func(data)
    
    # Process in chunks
    results = []
    for i in range(0, len(data), chunk_size_elements):
        chunk = data[i:i + chunk_size_elements]
        processed_chunk = processing_func(chunk)
        results.append(processed_chunk)
    
    return np.concatenate(results)


def main():
    """
    Main function to start the optimized PPG Processing GUI application.
    Creates the root window and initializes the application with multiprocessing support.
    """
    # Set multiprocessing start method for better compatibility
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Method already set
    
    # Create main window
    root = tk.Tk()
    
    # Set application icon and styling
    root.configure(bg='white')
    
    # Initialize application
    app = PPGProcessingApp(root)
    
    # Configure window closing behavior
    def on_closing():
        """Handle application shutdown."""
        if messagebox.askokcancel("Quit", "Do you want to quit the application?"):
            root.quit()
            root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    # Display optimization info
    print(f"PPG Processing GUI initialized with {multiprocessing.cpu_count()} CPU cores available")
    print(f"Default worker processes: {max(1, multiprocessing.cpu_count() - 1)}")
    
    # Start the GUI event loop
    root.mainloop()


if __name__ == "__main__":
    # Ensure multiprocessing compatibility when frozen into an executable.
    import sys
    if getattr(sys, 'frozen', False):
        multiprocessing.freeze_support()
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        # start method has already been set in this process
        pass
    main()
