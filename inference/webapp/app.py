# -*- coding: utf-8 -*-
"""
XRD 指标化推理 Web 服务 — Flask 入口

路由：
    GET  /              → 渲染上传页面
    POST /upload        → 接收 .xyd 文件，启动推理，返回任务 ID
    GET  /result/<task_id>  → 获取推理结果（JSON）
    GET  /download/<task_id>/<type> → 下载结果文件
"""
import os
import sys
import uuid
import json
import zipfile
import io
import logging
import numpy as np
from datetime import datetime

INFERENCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, INFERENCE_DIR)

import io
from contextlib import redirect_stdout

from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for
from werkzeug.utils import secure_filename

from src.pipeline import InferencePipeline

# 配置日志：让 pipeline 和 cache 模块的 INFO 级日志输出到控制台
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

def replace_nan(obj):
    if isinstance(obj, dict):
        return {k: replace_nan(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [replace_nan(item) for item in obj]
    elif isinstance(obj, tuple):
        return [replace_nan(item) for item in obj]
    elif isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return replace_nan(obj.tolist())
    else:
        return obj

app.config['UPLOAD_FOLDER'] = os.path.join(INFERENCE_DIR, 'uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(INFERENCE_DIR, 'outputs')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'xyd', 'xy', 'txt', 'csv'}

tasks = {}
pipeline = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def init_pipeline():
    global pipeline
    if pipeline is None:
        pipeline = InferencePipeline(
            wavelength=1.54056,
            min_probability=0.5,
        )


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        task_id = str(uuid.uuid4())[:8]
        filename = secure_filename(file.filename)
        xyd_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{task_id}_{filename}")
        file.save(xyd_path)
        
        tasks[task_id] = {
            'status': 'processing',
            'filename': filename,
            'task_id': task_id,
            'start_time': datetime.now().isoformat(),
            'xyd_path': xyd_path,
            'result': None,
        }
        
        try:
            init_pipeline()
            output_dir = os.path.join(app.config['OUTPUT_FOLDER'], task_id)
            os.makedirs(output_dir, exist_ok=True)
            
            captured_output = io.StringIO()
            with redirect_stdout(captured_output):
                result = pipeline.run(xyd_path, output_dir, generate_html=False)
            
            pipeline_output = captured_output.getvalue()
            print("[PIPELINE OUTPUT]")
            print(pipeline_output[-2000:] if len(pipeline_output) > 2000 else pipeline_output)
            print("[END PIPELINE OUTPUT]")
            
            # 检查流水线是否返回错误结果
            if result.get('status') == 'error':
                error_step = result.get('error_step', 'unknown')
                error_msg = result.get('error_message', 'Unknown error')
                recoverable = result.get('recoverable', False)
                logger.error(f"Pipeline error at step '{error_step}': {error_msg}")
                tasks[task_id]['status'] = 'error'
                tasks[task_id]['error'] = error_msg
                tasks[task_id]['error_step'] = error_step
                return jsonify({
                    'task_id': task_id,
                    'status': 'error',
                    'message': error_msg,
                    'error_step': error_step,
                    'recoverable': recoverable,
                }), 422 if recoverable else 500
            
            best_candidate = result.get('best_candidate')
            best_candidate_clean = None
            if best_candidate:
                best_candidate_clean = {k: v for k, v in best_candidate.items() 
                                        if not hasattr(v, 'to_dict')}
            
            top5_clean = []
            for cand in result.get('top5_with_refinement', []):
                cand_clean = {k: v for k, v in cand.items() if not hasattr(v, 'to_dict')}
                print(f"[DEBUG] cand keys: {list(cand.keys())}")
                print(f"[DEBUG] cand sg_nums: {cand.get('sg_nums')}")
                print(f"[DEBUG] cand sg_names: {cand.get('sg_names')}")
                
                theoretical_peaks = cand.get('theoretical_peaks', [])
                theo_clean = []
                for theo in theoretical_peaks:
                    theo_dict = {k: v for k, v in theo.items() if not hasattr(v, 'to_dict')}
                    if 'peaks_df' in theo and hasattr(theo['peaks_df'], 'to_dict'):
                        theo_dict['peaks_df'] = theo['peaks_df'].to_dict('records')
                    theo_clean.append(theo_dict)
                cand_clean['theoretical_peaks'] = theo_clean
                
                hkl_assignment = cand.get('hkl_assignment', [])
                hkl_clean = []
                for hkl in hkl_assignment:
                    hkl_dict = {k: v for k, v in hkl.items() if not hasattr(v, 'to_dict')}
                    if 'hkl_df' in hkl and hasattr(hkl['hkl_df'], 'to_dict'):
                        hkl_dict['hkl_df'] = hkl['hkl_df'].to_dict('records')
                    hkl_clean.append(hkl_dict)
                cand_clean['hkl_assignment'] = hkl_clean
                
                refinement_list = cand.get('refinement', [])
                refinement_clean = []
                for ref in refinement_list:
                    ref_dict = {k: v for k, v in ref.items() if not hasattr(v, 'to_dict')}
                    if 'refined_hkl_df' in ref and hasattr(ref['refined_hkl_df'], 'to_dict'):
                        ref_dict['refined_hkl_df'] = ref['refined_hkl_df'].to_dict('records')
                    if 'refined_theo_peaks' in ref and hasattr(ref['refined_theo_peaks'], 'to_dict'):
                        ref_dict['refined_theo_peaks'] = ref['refined_theo_peaks'].to_dict('records')
                    refinement_clean.append(ref_dict)
                cand_clean['refinement'] = refinement_clean
                top5_clean.append(cand_clean)
        
            # 处理 Pawley 数据（不再在 run() 中执行）
            top5_pawley_clean = []
            
            global_ranking_clean = []
            for item in result.get('global_ranking', []):
                item_clean = {k: v for k, v in item.items() if not hasattr(v, 'to_dict')}
                global_ranking_clean.append(item_clean)
            
            raw_data_df = result.get('raw_data')
            raw_data_dict = raw_data_df.to_dict('records') if hasattr(raw_data_df, 'to_dict') else []
                
            intermediate = result.get('intermediate', {})
            intermediate_dict = {}
            for k, v in intermediate.items():
                if isinstance(v, np.ndarray):
                    intermediate_dict[k] = v.tolist()
                else:
                    intermediate_dict[k] = v
                
            result_for_json = {
                'task_id': task_id,
                'filename': filename,
                'status': 'completed',
                'n_peaks': len(result.get('peaks_df', [])),
                'top_n_count': len(result.get('top5', [])),
                'global_ranking_count': len(result.get('global_ranking', [])),
                'best_candidate': best_candidate_clean,
                'top5': top5_clean,
                'top5_with_pawley': [],
                'pawley_global_ranking': [],
                'global_ranking': global_ranking_clean,
                'peaks_df': result.get('peaks_df', []).to_dict('records') if hasattr(result.get('peaks_df'), 'to_dict') else [],
                'raw_data': raw_data_dict,
                'raw_data_length': len(raw_data_dict),
                'intermediate': intermediate_dict,
            }
                
            result_for_json = replace_nan(result_for_json)
                
            html_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_visualization.html")
            if os.path.exists(html_path):
                result_for_json['html_path'] = html_path
                
            tasks[task_id]['result'] = result_for_json
            tasks[task_id]['status'] = 'completed'
            tasks[task_id]['end_time'] = datetime.now().isoformat()
                
            return jsonify({'task_id': task_id, 'status': 'completed'})
        
        except Exception as e:
            tasks[task_id]['status'] = 'error'
            tasks[task_id]['error'] = str(e)
            import traceback
            error_trace = traceback.format_exc()
            print(f"Error processing {filename}: {error_trace}")
            return jsonify({'task_id': task_id, 'status': 'error', 'message': str(e)}), 500
    
    return jsonify({'error': 'File type not allowed'}), 400


@app.route('/result/<task_id>')
def get_result(task_id):
    try:
        task = tasks.get(task_id)
        if not task:
            return jsonify({'error': 'Task not found'}), 404
        
        if task['status'] == 'completed':
            result_data = replace_nan(task['result'])
            return jsonify(result_data)
        elif task['status'] == 'error':
            return jsonify({'status': 'error', 'message': task.get('error', 'Unknown error')}), 500
        else:
            return jsonify({'status': 'processing'})
    except Exception as e:
        import traceback
        error_msg = str(e)
        traceback_str = traceback.format_exc()
        print(f"Error in /result/{task_id}: {error_msg}")
        print(traceback_str)
        return jsonify({'error': error_msg}), 500


@app.route('/pawley/<task_id>', methods=['POST'])
def run_pawley(task_id):
    try:
        task = tasks.get(task_id)
        if not task:
            return jsonify({'error': 'Task not found'}), 404
        
        if task['status'] != 'completed':
            return jsonify({'error': 'Task not completed yet'}), 400
        
        if task.get('result') is None:
            return jsonify({'error': 'Task result is empty'}), 400
        
        if 'top5' not in task['result']:
            return jsonify({'error': 'Task result missing top5 data'}), 400
        
        init_pipeline()
        
        output_dir = os.path.join(app.config['OUTPUT_FOLDER'], task_id)
        filename = task['filename']
        base_name = os.path.splitext(filename)[0]
        
        xyd_path = task['xyd_path']
        from src.data_loader import load_xyd
        raw_data = load_xyd(xyd_path)
        
        top5_with_refinement = task['result']['top5']
        
        if not isinstance(top5_with_refinement, list) or len(top5_with_refinement) == 0:
            return jsonify({'error': 'No refinement data available'}), 400
        
        captured_output = io.StringIO()
        with redirect_stdout(captured_output):
            pawley_result = pipeline.run_pawley(
                top5_with_refinement,
                raw_data,
                output_dir=output_dir,
                base_name=base_name,
            )
        
        pawley_output = captured_output.getvalue()
        print("[PAWLEY OUTPUT]")
        print(pawley_output)
        print("[END PAWLEY OUTPUT]")
        
        top5_pawley_clean = []
        for cand in pawley_result.get('top5_with_pawley', []):
            cand_clean = {k: v for k, v in cand.items() if not hasattr(v, 'to_dict') and k != 'pawley'}

            pawley_list = cand.get('pawley', [])
            pawley_clean = []
            for pawley in pawley_list:
                pawley_dict = {k: v for k, v in pawley.items() if not hasattr(v, 'to_dict')}
                if 'refined_positions' in pawley and isinstance(pawley['refined_positions'], (list, np.ndarray)):
                    pawley_dict['refined_positions'] = list(pawley['refined_positions'])
                pawley_clean.append(pawley_dict)
            cand_clean['pawley'] = pawley_clean
            top5_pawley_clean.append(cand_clean)
        
        task['result']['top5_with_pawley'] = top5_pawley_clean
        task['result']['pawley_global_ranking'] = pawley_result.get('global_ranking', [])
        
        return jsonify(replace_nan({'status': 'completed', 'message': 'Pawley refinement completed'}))
    
    except Exception as e:
        import traceback
        error_msg = str(e)
        traceback_str = traceback.format_exc()
        print(f"Pawley refinement error: {error_msg}")
        print(traceback_str)
        return jsonify({'error': error_msg}), 500


@app.route('/download/<task_id>/<file_type>')
def download_file(task_id, file_type):
    task = tasks.get(task_id)
    if not task or task['status'] != 'completed':
        return jsonify({'error': 'Task not found or not completed'}), 404
    
    output_dir = os.path.join(app.config['OUTPUT_FOLDER'], task_id)
    
    filename = os.path.splitext(task['filename'])[0]
    
    if file_type == 'peaks':
        csv_name = f"{task_id}_{filename}_peaks.csv"
        return send_from_directory(output_dir, csv_name, as_attachment=True)
    elif file_type == 'theoretical':
        files = []
        theoretical_dir = os.path.join(output_dir, 'theoretical')
        if os.path.exists(theoretical_dir):
            for f in os.listdir(theoretical_dir):
                if f.startswith(f"{task_id}_{filename}_rank"):
                    files.append(os.path.join(theoretical_dir, f))
        if not files:
            return jsonify({'error': 'Theoretical peaks files not found'}), 404
        return create_zip(files, f"{filename}_theoretical_peaks.zip")
    elif file_type == 'hkl':
        files = []
        hkl_dir = os.path.join(output_dir, 'hkl')
        if os.path.exists(hkl_dir):
            for f in os.listdir(hkl_dir):
                if f.startswith(f"{task_id}_{filename}_rank"):
                    files.append(os.path.join(hkl_dir, f))
        if not files:
            return jsonify({'error': 'HKL assignment files not found'}), 404
        return create_zip(files, f"{filename}_hkl_assignment.zip")
    elif file_type == 'refined':
        files = []
        refined_dir = os.path.join(output_dir, 'refined')
        if os.path.exists(refined_dir):
            for f in os.listdir(refined_dir):
                if f.startswith(f"{task_id}_{filename}_rank"):
                    files.append(os.path.join(refined_dir, f))
        if not files:
            return jsonify({'error': 'Refined files not found'}), 404
        return create_zip(files, f"{filename}_refined_results.zip")
    elif file_type == 'pawley':
        files = []
        pawley_dir = os.path.join(output_dir, 'pawley')
        if os.path.exists(pawley_dir):
            for f in os.listdir(pawley_dir):
                if f.startswith(f"{filename}_rank"):
                    files.append(os.path.join(pawley_dir, f))
        if not files:
            return jsonify({'error': 'Pawley refinement files not found'}), 404
        return create_zip(files, f"{filename}_pawley_refinement.zip")
    elif file_type == 'shelx':
        files = []
        # 从 4 个子目录收集所有 .hkl 文件
        for subdir in ['theoretical', 'hkl', 'refined', 'pawley']:
            sub_path = os.path.join(output_dir, subdir)
            if os.path.exists(sub_path):
                for f in os.listdir(sub_path):
                    if f.endswith('.hkl'):
                        files.append(os.path.join(sub_path, f))
        if not files:
            return jsonify({'error': 'No SHELX HKL files found'}), 404
        return create_zip(files, f"{filename}_shelx_hkl.zip")
    elif file_type == 'html':
        csv_name = f"{filename}_visualization.html"
        return send_from_directory(output_dir, csv_name, as_attachment=True)
    elif file_type == 'xyd':
        return send_from_directory(app.config['UPLOAD_FOLDER'], f"{task_id}_{task['filename']}", as_attachment=True)
    elif file_type == 'all':
        files = []
        peaks_file = os.path.join(output_dir, f"{task_id}_{filename}_peaks.csv")
        if os.path.exists(peaks_file):
            files.append(peaks_file)
        
        theoretical_dir = os.path.join(output_dir, 'theoretical')
        if os.path.exists(theoretical_dir):
            for f in os.listdir(theoretical_dir):
                if f.startswith(f"{task_id}_{filename}_rank"):
                    files.append(os.path.join(theoretical_dir, f))
        
        hkl_dir = os.path.join(output_dir, 'hkl')
        if os.path.exists(hkl_dir):
            for f in os.listdir(hkl_dir):
                if f.startswith(f"{task_id}_{filename}_rank"):
                    files.append(os.path.join(hkl_dir, f))
        
        refined_dir = os.path.join(output_dir, 'refined')
        if os.path.exists(refined_dir):
            for f in os.listdir(refined_dir):
                if f.startswith(f"{task_id}_{filename}_rank"):
                    files.append(os.path.join(refined_dir, f))

        # 收集所有 SHELX .hkl 文件
        for subdir in ['theoretical', 'hkl', 'refined', 'pawley']:
            sub_path = os.path.join(output_dir, subdir)
            if os.path.exists(sub_path):
                for f in os.listdir(sub_path):
                    if f.endswith('.hkl'):
                        files.append(os.path.join(sub_path, f))

        html_file = os.path.join(output_dir, f"{filename}_visualization.html")
        if os.path.exists(html_file):
            files.append(html_file)
        
        xyd_file = os.path.join(app.config['UPLOAD_FOLDER'], f"{task_id}_{task['filename']}")
        if os.path.exists(xyd_file):
            files.append(xyd_file)
        
        if not files:
            return jsonify({'error': 'No files found'}), 404
        return create_zip(files, f"{filename}_all_results.zip")
    else:
        return jsonify({'error': 'Unknown file type'}), 400


def create_zip(file_paths, zip_name):
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in file_paths:
            arcname = os.path.basename(file_path)
            zip_file.write(file_path, arcname=arcname)
    zip_buffer.seek(0)
    
    from flask import send_file
    return send_file(
        zip_buffer,
        mimetype='application/zip',
        as_attachment=True,
        download_name=zip_name
    )


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'pipeline_loaded': pipeline is not None})


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found', 'message': str(error)}), 404


@app.errorhandler(400)
def bad_request(error):
    return jsonify({'error': 'Bad request', 'message': str(error)}), 400


@app.errorhandler(500)
def internal_error(error):
    import traceback
    error_trace = traceback.format_exc()
    print(f"Internal error: {error_trace}")
    return jsonify({'error': 'Internal server error', 'message': str(error)}), 500


@app.errorhandler(Exception)
def handle_exception(error):
    import traceback
    error_trace = traceback.format_exc()
    print(f"Unhandled exception: {error_trace}")
    return jsonify({'error': 'Unexpected error', 'message': str(error)}), 500


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
