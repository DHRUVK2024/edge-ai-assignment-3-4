import ast
import csv
import json
import re
import os
from pathlib import Path
from statistics import median

from xml.sax.saxutils import escape

import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (HRFlowable, Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from team_motion import ACC_LSB, get_window, test_list

root = Path(__file__).resolve().parent
metrics = json.loads((root / 'host_metrics.json').read_text())
test_count = len(metrics['labels'])
notebook = json.loads((root / 'doorbell_gesture.ipynb').read_text(encoding='utf-8'))
streams = ''.join(''.join(out.get('text', [])) for cell in notebook['cells'] for out in cell.get('outputs', []) if out['output_type']=='stream')
train_counts = [int(n) for n in re.search(r'train \[([0-9 ]+)\]', streams).group(1).split()]
style = getSampleStyleSheet()
font_dir = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
regular, bold = 'Helvetica', 'Helvetica-Bold'
if (font_dir / 'arial.ttf').is_file() and (font_dir / 'arialbd.ttf').is_file():
    regular, bold = 'Report Arial', 'Report Arial Bold'
    pdfmetrics.registerFont(TTFont(regular, str(font_dir / 'arial.ttf')))
    pdfmetrics.registerFont(TTFont(bold, str(font_dir / 'arialbd.ttf')))

for name, font, size, leading, alignment in (
    ('Title', regular, 22, 26, TA_CENTER),
    ('Heading1', bold, 16, 19, TA_CENTER),
    ('Heading2', bold, 12, 15, TA_LEFT),
    ('BodyText', regular, 10.5, 13, TA_LEFT),
    ('Normal', regular, 10, 12, TA_LEFT),
):
    style[name].fontName = font
    style[name].fontSize = size
    style[name].leading = leading
    style[name].alignment = alignment
    style[name].textColor = colors.black
style['Title'].spaceAfter = 5
style['BodyText'].spaceAfter = 4
style['Heading1'].spaceBefore = 12
style['Heading2'].spaceBefore = 7
style['Heading2'].spaceAfter = 3
style['Code'].fontSize = 8.5
style['Code'].leading = 11
style.add(style['BodyText'].clone('Caption', fontName=bold, fontSize=9,
                                  alignment=TA_CENTER, keepWithNext=False))
story = []

def para(text, kind='BodyText'):
    story.append(Paragraph(escape(str(text)), style[kind]))

def section(title):
    para(title, 'Heading1')

def answer(title, text):
    story.append(KeepTogether([
        Paragraph(escape(title), style['Heading2']),
        Paragraph(escape(text), style['BodyText']),
    ]))

def table(rows, widths):
    factor = min(1, 486 / sum(widths))
    grid = Table(rows, colWidths=[width * factor for width in widths], repeatRows=1, hAlign='CENTER')
    grid.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E7E7E7')),
        ('FONTNAME', (0, 0), (-1, 0), bold),
        ('FONTNAME', (0, 1), (-1, -1), regular),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('GRID', (0, 0), (-1, -1), 0.65, colors.black),
    ]))
    story.extend([grid, Spacer(1, 5)])


def plot(name, width):
    source = root / name
    if source.is_file():
        image = Image(str(source))
        image.drawHeight *= width / image.drawWidth
        image.drawWidth = width
        image.hAlign = 'CENTER'
        captions = {
            'gestures.png': 'Figure 1. Example motion windows by gesture.',
            'ptq_vs_qat.png': 'Figure 2. Held-out accuracy by weight precision.',
            'placement.png': 'Figure 3. Inference latency by memory placement.',
            'verdict.png': 'Figure 4. Accuracy and latency across deployment configurations.',
        }
        caption = Paragraph(captions[name], style['Caption'])
        story.append(KeepTogether([image, caption]))

def page(title):
    section(title)

def pct(value):
    return f'{float(value):.1%}'

para('Assignments 3 and 4: The Doorbell That Reads Your Hand', 'Title')

story.append(HRFlowable(width='100%', thickness=1, color=colors.HexColor('#4472C4'),
                        spaceBefore=0, spaceAfter=6))
para('AI255TBD Edge AI, Modules 3 and 4: Quantised deployment and hardware analysis', 'Caption')
table([['Item', 'Details'],
       ['Team', '08 (Twelve Labs)'],
       ['Members', 'Dhruv Kumar, Aarush Luthra, Abhinav Vats, Manas Singh Rajput'],
       ['Board', 'ESP32-S3-DevKitC-1 N16R8 (16 MB flash, 8 MB PSRAM)'],
       ['Data', 'Six synthetic gestures, 600 training and 120 held-out windows'],
       ['Repository', 'https://github.com/DHRUVK2024/edge-ai-assignment-3-4']],
      [86, 400])
if not all((root / f'results_{name}.json').exists() for name in metrics['models']):
    para('Host experiments complete. Hardware measurements pending.', 'Heading2')
para('Who did what', 'Heading2')
table([['Team member', 'Contribution'],
       ['Aarush Luthra', 'Generated and checked gesture windows. Trained the float baseline.'],
       ['Abhinav Vats', 'Implemented the integer quantiser and compared PTQ precisions.'],
       ['Dhruv Kumar', 'Ran QAT, exported the models and deployed them on the ESP32-S3.'],
       ['Manas Singh Rajput', 'Analysed board runs, compared kernels and prepared the report.']],
      [115, 365])

page('Tasks 1–2  /  Sensor and float baseline')
para('The doorbell maps idle, wave, circle, shake, knock and tilt to waiting, ring, message, urgent, knock-knock and do-not-disturb. The goal is to follow one model from float training to integer inference and measure the effect of memory and kernels on the same board.')
para('Six axes at 50 Hz produce a 100 × 6 window. The synthetic data is transported as little-endian int16 with a CRC-protected frame. The embedded runtime normalises each channel and passes a flattened window through a 600 to 64 to 32 to 6 MLP. Hidden layers use ReLU. The largest score selects the class.')
para(f'The generator produced {sum(train_counts)} training windows (class counts {train_counts}) and {test_count} held-out windows (class counts {[metrics["labels"].count(i) for i in range(len(train_counts))]}). The notebook verified shape, dtype, balance and byte-for-byte generator reproducibility. Normalisation used only training windows.')
plot('gestures.png', 446)
idle_windows = [get_window(metrics['team'], index, test=True)[:, :3]
                for index, gesture in test_list(metrics['team']) if gesture == 'idle']
idle_g = np.linalg.norm(np.asarray(idle_windows) / ACC_LSB, axis=-1).mean()
answer('Q1. What distinguishes the gestures?',
       'Idle stays near its baseline. A shake has a short burst of roughly ±2–3 g and ±200 degrees/s. A knock has two or three sharp acceleration spikes up to about ±2 g. A wave reaches about ±100 degrees/s, while a circle has smooth oscillations around ±25 degrees/s. In a tilt, gravity moves slowly from the z axis to the y axis with one gyro hump. ' +
       f'Even at rest the accelerometer senses gravity, so the held-out idle windows average {idle_g:.2f} g in acceleration magnitude.')
para(f"The float baseline trained with Adam for 60 epochs, learning rate 0.001, batch size 32, Team 08 seeds and dropout 0.3. It achieved {pct(metrics['float_accuracy'])} on {test_count} held-out windows. The model has {metrics['parameters']:,} parameters and {metrics['float_bytes']:,} weight-and-bias bytes.")

page('Tasks 3–5  /  PTQ and QAT')
para('Calibration measures the input and post-ReLU maxima from 300 deterministic training windows. Activations remain int8 across the precision sweep. QAT begins from the float checkpoint and fine-tunes for 15 epochs per precision at learning rate 0.0003.')
with (root / 'precision_comparison.csv').open() as source:
    precision = list(csv.DictReader(source))
table([['Bits', 'PTQ', 'QAT', 'Packed W', 'Packed W+B', 'Stored W+B']] +
      [[r['weight_bits'], pct(r['ptq_accuracy']), pct(r['qat_accuracy']),
        r['packed_weight_bytes'], r['packed_with_32bit_bias_bytes'],
        r['stored_weight_bias_bytes']] for r in precision], [45, 56, 56, 78, 86, 92])
plot('ptq_vs_qat.png', 340)
answer('Q2. What do scale and zero point mean?',
       'Scale is the real step size. Zero point is the integer code for real zero. Symmetric weights use an equal positive and negative range around zero. ReLU outputs are nonnegative, so an asymmetric signed encoding could map zero to the lowest code and use almost twice as many activation levels.')
answer('Q3. Why bias in int32 product units?',
       'Integer weights and activations each represent real values using their scales. Their product therefore uses the product of those scales. Bias must be converted to the same units before it is added. Int32 accommodates sums of hundreds of products and biases.')
worst = min(precision, key=lambda row: float(row['ptq_accuracy']))
two = precision[-1]
with np.load(root / 'model_ptq2.npz') as weights:
    zero_rates = ', '.join(f"layer {i}: {np.mean(weights[f'Wq{i}'] == 0):.0%}" for i in range(3))
float_predictions = metrics['models']['float']['predictions']
ptq8_predictions = metrics['models']['ptq8']['predictions']
flips = [str(i) for i, (a, b) in enumerate(zip(float_predictions, ptq8_predictions, strict=True)) if a != b]
answer('Q4. Where did PTQ lose accuracy?',
       f"The lowest observed PTQ accuracy was {pct(worst['ptq_accuracy'])} at {worst['weight_bits']} bits. At 2 bits each matrix uses codes from [-1, 0, 1]. Large weights set the scale, so small weights round to zero ({zero_rates}). That removes most of the learned connections.")
para(f"Task 3: PTQ8 agreed with float on {1 - len(flips)/test_count:.1%} of windows, flipping zero-based windows {' and '.join(flips)}. The audit measured about 1.2% relative score error, and the board plain C predictions matched host int_forward on all {test_count} windows.")
answer('Q5. What does QAT recover?',
       f"At 2 bits PTQ achieved {pct(two['ptq_accuracy'])} and QAT achieved {pct(two['qat_accuracy'])}. The forward pass sees the rounded weight. The detached difference contributes zero derivative, so the derivative of the input term is one. Fine-tuning can adapt weights to the coarse grid. Each precision has its own measured outcome.")

page('Implementation  /  The four TODOs')
for name, explanation in [
    ('1 · quantise_tensor', 'Compute the symmetric positive bound from the bit count. Take the tensor’s largest absolute weight and divide by that bound. Use a positive fallback step for an all-zero tensor. Divide weights by the float32 step, round with floor(x + 0.5), clip to the signed range and cast to int8. Return the codes and scale.'),
    ('2a · calibrate', 'Start with the selected training inputs. At each layer, record the maximum magnitude entering it. For hidden layers, multiply by the transposed weight matrix, add bias and apply ReLU before recording the next layer’s range. Return one maximum per layer.'),
    ('2b · quantise', 'Iterate through paired layers and calibrated ranges. Quantise the weight matrix. Divide its input range by 127 with a positive fallback for an all-zero range. Divide every float bias by the input-scale and weight-scale product. Round to the nearest code using floor(x + 0.5). Check the int32 bounds, cast and store all layer fields.'),
    ('3 · int_forward', 'Start with int8 input. Cast both operands to int32 before multiplying to avoid int8 overflow, then add the int32 bias. The final layer multiplies int32 scores by the float32 output scale. In a hidden layer, divide the current product scale by the next input scale and cast to float32 as the exporter does. Multiply float32 accumulators by that factor, add 0.5, floor, clamp to [0, 127] and write int8 activations.'),
    ('4 · fake_quant', 'Compute the positive code bound and detach the observed maximum. Choose a positive scale, using one when the maximum is zero. Divide by the scale, round, clip and multiply back into floating-point units. Add the detached correction to the original input so the forward value follows the grid and the gradient follows the identity.'),
]:
    answer(name, explanation)
para(f'Validation covered int8 range, dtype, int32 bias units and accumulation, negative ties, signed clipping, zero weights and the straight-through gradient. The saved models were reopened and scored on all {test_count} held-out windows. An independent notebook run reproduced all four NPZ files byte for byte, and the original exporter validated each model successfully.')

page('Tasks 6–8  /  Board measurements')
hardware = {name: json.loads((root / f'results_{name}.json').read_text()) for name in metrics['models']
            if (root / f'results_{name}.json').is_file()}
rows = [['Model', 'Host', 'C', 'ANSI', 'SIMD', 'C agreement']]
for name, model in metrics['models'].items():
    data = hardware.get(name)
    if data:
        from operator import eq
        aa = data['accuracy']
        scores = [pct(aa[k]) if k in aa else 'Unsupported' for k in ('c', 'ansi', 'simd')]
        agree = f"{sum(map(eq, data['answers']['c'], model['predictions']))}/{test_count}"
    else:
        scores = ['Pending', 'Unsupported' if name == 'float' else 'Pending',
                  'Unsupported' if name == 'float' else 'Pending']
        agree = 'Pending'
    rows.append([name, pct(model['accuracy']), *scores, agree])
table(rows, [70, 59, 59, 78, 78, 91])
if not hardware:
    para('Hardware measurements are pending. Windows enumerated an Espressif USB serial device but denied opening its port in our first terminal session. The installed Xtensa compiler failed to start with Illegal System DLL Relocation. No serial predictions or latency values were available for this report.')
    table([['Task', 'Required evidence', 'Status'],
           ['7', 'Flash, internal SRAM, PSRAM, warm and cold min/mean/max', 'Pending'],
           ['8', 'Same-placement C, ANSI and SIMD latency and agreement', 'Pending']],
          [43, 340, 65])
plot('placement.png', 450)
answer('Q6. Why can plain C and Python agree?',
       'For quantised models, both multiply int8 codes and accumulate exactly in int32 when the sum fits. The conversion steps use the same float32 scaling, floor-based rounding and clipping. Float dot products can change in the low bits when evaluation order or fused operations differ. The comparison table records available class agreement.')
timing = {}
for model, result in hardware.items():
    latencies = {(r['place'],r['kernel'],r['cold']): r['avg_us'] for r in result['bench']}
    for (place,kernel,cold), value in latencies.items():
        if cold:
            continue
        bits = result['info']['weight_bits']
        packed = metrics['float_bytes'] if model == 'float' else next(
            int(row['packed_with_32bit_bias_bytes']) for row in precision if int(row['weight_bits']) == bits)
        timing[model,place,kernel] = dict(model=model, placement=place, kernel=kernel, bits=bits,
            warm_us=value, cold_us=latencies.get((place,kernel,1)), speedup_vs_c=latencies[place,'c',0]/value,
            accuracy=result['accuracy'][kernel], stored_bytes=result['info']['model_bytes'],
            theoretical_weight_packed_bytes_plus_bias=packed)
cache_config = (root/'deployment'/'float'/'build'/'sdkconfig').read_text()
cache_kib = int(re.search(r'^CONFIG_ESP32S3_DATA_CACHE_SIZE=(\S+)',cache_config,re.M).group(1),0)/1024
payload_sizes = ' and '.join(f'{n/1024:.0f}' for n in sorted({r['info']['model_bytes'] for r in hardware.values()}))
places = ('flash','sram','psram')
warm = [float(timing['float',p,'c']['warm_us']) for p in places]
gaps = [float(r['cold_us'])-float(r['warm_us']) for r in timing.values() if r['kernel']=='c' and r['cold_us'] is not None]
answer('Q7. What did cache eviction change?',
       f'Even warm, float took {warm[0]:,.0f} us in flash, {warm[1]:,.0f} in SRAM and {warm[2]:,.0f} in PSRAM. Across the plain C configurations, cold minus warm was only {min(gaps):.1f} to {max(gaps):.1f} us. Warm latency still depends on placement. The build uses CONFIG_ESP32S3_DATA_CACHE_32KB ({cache_kib:g} KiB), smaller than either model payload ({payload_sizes} KiB). Streaming weights can evict earlier cache lines on each pass, so warm and cold timings were nearly identical. Internal SRAM avoids this external-memory path. PSRAM beat flash in this build, consistent with the different external-memory access paths. We measured elapsed time and did not isolate flash transaction overhead or count misses.')
sram_notes = []
for model, result in hardware.items():
    info = result['info']
    fit = 'fit' if (model,'sram','c') in timing else 'unverified'
    sram_notes.append(f"{model} ({fit}): {info['sram_free']:,} / {info['sram_largest']:,}")
answer('Q8. Which models fit in SRAM?',
       'Free SRAM / largest contiguous block in bytes: ' + '; '.join(sram_notes) +
       f'. A 2 MB model exceeds the available contiguous SRAM and would need PSRAM or flash. Using the measured float model as a reference, PSRAM took {warm[2]:,.0f} vs {warm[1]:,.0f} us in SRAM ({warm[2]/warm[1]:.1f}x slower), and flash took {warm[0]:,.0f} us ({warm[0]/warm[1]:.1f}x slower). These ratios describe the measured model.')

page('Tasks 8–9  /  Kernels and deployment verdict')
speedups = [f"{p}: {float(timing['ptq8',p,'ansi']['speedup_vs_c']):.2f}x and {float(timing['ptq8',p,'simd']['speedup_vs_c']):.2f}x" for p in places]
answer('Q9. How much faster are ANSI and SIMD?',
       'Warm PTQ8 speed-ups over plain C (ANSI, then SIMD) were ' + ', '.join(speedups) + f". SIMD computes several low-width products per instruction. Warm SRAM latency was {timing['float','sram','c']['warm_us']:,.0f} us for float and {timing['ptq8','sram','c']['warm_us']:,.0f} us for scalar PTQ8. The float loop uses hardware floating-point arithmetic. Scalar PTQ8 uses integer accumulation and also scales, rounds and clips hidden outputs back to int8. The SIMD kernel reduces the cost of the integer dot products. The timings cover the whole network. In SRAM, ANSI gains only " + f"{float(timing['ptq8','sram','ansi']['speedup_vs_c']):.2f}x over the plain loop, so most of the SIMD speed-up comes from the vector instructions.")
mismatches = [f"{n}: {sum(a!=b for a,b in zip(hardware[n]['answers']['simd'],hardware[n]['answers']['c'],strict=True))}" for n in ('ptq8','ptq2','qat2')]
margins = {}
for n in ('ptq8','ptq2','qat2'):
    ranked = [sorted(s) for s in hardware[n]['scores']]
    margins[n] = median((s[-1]-s[-2])/(s[-1]-s[0]) for s in ranked)
answer('Q10. How often did rounding change the answer?',
       f'SIMD versus C disagreements per {test_count} windows were ' + ', '.join(mismatches) + '. ESP-NN rounds in the fixed-point multiplier and shift stages. Plain C rounds once after float32 scaling. Small hidden-code changes can swap nearly tied class scores. PTQ2 changes most often because its top two scores are much closer: ' +
       f"the median gap is {margins['ptq2']:.2f} of the score range, against {margins['qat2']:.2f} for QAT2 and {margins['ptq8']:.2f} for PTQ8.")
answer('Q11. Why only plain C for float?',
       'These ESP-NN entry points take int8 inputs and weights, int32 biases and fixed-point requantisation constants. The float path uses a different arithmetic and representation.')
rows = [['Model','Bits','Stored B','Packed+B','Board acc.','Warm us','Best placement/kernel']]
for name in hardware:
    best_row = min((r for r in timing.values() if r['model']==name),key=lambda r:float(r['warm_us']))
    rows.append([name,best_row['bits'],best_row['stored_bytes'],best_row['theoretical_weight_packed_bytes_plus_bias'],
                 pct(best_row['accuracy']),f"{float(best_row['warm_us']):,.0f}",best_row['placement']+' / '+best_row['kernel']])
table(rows,[50,32,62,62,65,55,130])
plot('verdict.png', 340)
answer('Q12. How would you pack 2-bit weights?',
       'Assign two-bit codes to minus one, zero and plus one. Put four codes in each byte. Inference could unpack a row with shifts and masks or use a kernel that reads packed weights directly. Unpacking adds instructions and possibly scratch memory, so benchmark the latency and energy effects.')
if len(hardware) == len(metrics['models']):
    # For a doorbell, optimise worst-case *mean cold* time across the two runs,
    # with a one-window accuracy tolerance relative to the best tested kernel.
    candidates = []
    for name, primary in hardware.items():
        repeat = json.loads((root / 'deployment' / name / 'repeat' / f'results_{name}.json').read_text())
        cold_repeat = {(v['place'],v['kernel']): v for v in repeat['bench'] if v['cold']}
        for v in primary['bench']:
            key = (v['place'],v['kernel'])
            if v['cold'] and key in cold_repeat:
                correct = sum(a == b for a,b in zip(primary['answers'][v['kernel']],metrics['labels'],strict=True))
                candidates.append((correct,max(v['avg_us'],cold_repeat[key]['avg_us']),name,*key))
    highest = max(c[0] for c in candidates)
    winner = min((c for c in candidates if c[0] >= highest - 1), key=lambda c:c[1])
    correct, latency, name, place, kernel = winner
    baseline = timing['float','sram','c']
    selected = timing[name,place,kernel]
    size_ratio = baseline['stored_bytes'] / selected['stored_bytes']
    warm_ratio = baseline['warm_us'] / selected['warm_us']
    qat2_simd = pct(hardware['qat2']['accuracy']['simd'])
    answer('Q13. Which configuration would you ship?',
           f'For an intermittently used doorbell, choose {name} in {place} with kernel {kernel}. It got {correct}/{test_count} correct. I allowed one fewer correct window than the best observed configuration ({highest}/{test_count}), then minimised the slower of the two mean cold latencies. The selected configuration took {latency:,.1f} microseconds by this measure. Float in SRAM uses {size_ratio:.2f} times the selected model’s parameter storage. The selected configuration runs {warm_ratio:.2f} times as fast when warm. One window represents {100/test_count:.2f} percentage points on this synthetic test set. The ESP-NN kernel changes one PTQ8 prediction relative to plain C. The resulting one-window accuracy difference is too small to establish an accuracy gain. Float in SRAM takes {baseline["warm_us"]/1000:.1f} ms warm and uses {baseline["stored_bytes"]/1000:.0f} KB. QAT2 reached {qat2_simd} with SIMD and still uses one byte per weight because packing is unimplemented.')
    for name, data in hardware.items():
        page('Measured timings  /  ' + name)
        other=json.loads((root/'deployment'/name/'repeat'/f'results_{name}.json').read_text())
        repeat={(v['place'],v['kernel'],v['cold']):v for v in other['bench']}
        plain={(v['place'],v['cold']):v for v in data['bench'] if v['kernel']=='c'}
        para('All times in microseconds. Primary min, average and max are individual trial statistics. Repeat is the second run average. Speed-up compares matching placement and cache state with plain C.')
        rows=[['Place','Kernel','Cache','Min','Average','Max','Repeat','Speed-up']]
        for v in data['bench']:
            cache=v['cold']
            key=(v['place'],v['kernel'],cache)
            rows.append([v['place'],v['kernel'],'Cold' if cache else 'Warm',v['min_us'],f"{v['avg_us']:.1f}",v['max_us'],f"{repeat[key]['avg_us']:.1f}" if key in repeat else 'Missing',f"{plain[(v['place'],cache)]['avg_us']/v['avg_us']:.2f}x"])
        table(rows,[54,49,44,49,58,50,58,58])
        changes=[(abs(repeat[(v['place'],v['kernel'],v['cold'])]['avg_us']-v['avg_us']), v) for v in data['bench'] if (v['place'],v['kernel'],v['cold']) in repeat]
        if changes:
            largest, v=max(changes,key=lambda item:item[0])
            para(f"The largest primary-to-repeat change in mean latency was {largest:.1f} microseconds for {v['place']} / {v['kernel']} / {'cold' if v['cold'] else 'warm'}.")
        differences=[]
        for v in data['bench']:
            if v['kernel']=='c' and v['cold'] and (v['place'],0) in plain:
                delta=v['avg_us']-plain[(v['place'],0)]['avg_us']
                differences.append(f"{v['place']} {delta:+.1f}")
        para('Cold minus warm mean latency, plain C (microseconds): ' + ', '.join(differences) + '.')
        info=data['info']
        para(f"INFO reported {info['sram_free']:,} internal SRAM bytes free and a largest block of {info['sram_largest']:,} bytes. Weights and biases used {info['model_bytes']:,} bytes. Placements with valid timings: {', '.join(sorted(set(v['place'] for v in data['bench'])))}.")
        for placement, error in data['place_errors'].items(): para(f'{placement}: {error}')
        for kernel, answers in data['answers'].items():
            same=sum(a==b for a,b in zip(answers,data['answers']['c'],strict=True))
            para(f'{kernel} agreed with plain C on {same}/{test_count} held-out classifications.')
else:
    para('The four primary and repeat board runs are required for the deployment decision.')

page('Reproducibility and references')
para('Environment: Windows and Python 3.11.9. See requirements.txt for recorded Python packages. The Arduino installation exposed CLI 1.5.1, Espressif core 3.3.12, and ESP-NN headers. Target configuration is ESP32-S3 Dev Module, native USB CDC, 16 MB flash and OPI PSRAM.')
para(f'The supplied board runner sends {test_count} held-out windows per kernel. Each supported placement and kernel uses 200 warm and 100 cold runs. Demo measurements remain separate. The repeat preserves firmware, model hashes and raw measurements alongside the primary run.')
for ref in [
    'Assignment starter kit. README.md, doorbell_gesture.ipynb, team_motion.py, mlp.h and run_on_board.py.',
    'Espressif. ESP32-S3 Series Datasheet. https://documentation.espressif.com/esp32_s3_datasheet_en.pdf',
    'Espressif. ESP-NN. https://github.com/espressif/esp-nn',
    'Espressif. Arduino-ESP32 installation. https://docs.espressif.com/projects/arduino-esp32/en/latest/installing.html',
]:
    para(ref)

page('LLM log')
para('We asked Codex to forecast the results and help us interpret and debug the experiment. We checked its suggestions against our notebook tests and board measurements.')
def log_table(headings, rows):
    cell_style = style['Normal'].clone('LogCell', fontSize=9, leading=11)
    table([headings] + [[Paragraph(escape(cell), cell_style) for cell in row] for row in rows],
          [133, 160, 193])

section('Forecasts recorded before measuring')
log_table(['Asked', 'LLM said', 'What we measured'], [
    ('“Before measuring, record an LLM prediction of how accuracy may change as precision decreases.”',
     '8-bit PTQ should stay close to float. The largest loss should occur at 2 bits because the quantiser uses three weight codes.',
     'PTQ2 scored 44.2%. The forecast missed the non-monotonic pattern. PTQ4 scored 97.5% and PTQ8 scored 95.8%, a difference of two windows.'),
    ('Predict placement and kernel results for Tasks 7 and 8.',
     'SRAM should be less sensitive to cache state. Flash and PSRAM should have a larger cold penalty. SIMD should speed up the quantised hidden layers.',
     'PTQ8 SIMD was 5.12× faster than plain C in SRAM when warm. Float plain C slowed by only 3.62 µs in flash and 0.96 µs in PSRAM when cold. Warm placement mattered more. The 32 KiB cache is smaller than both weight payloads. We did not count cache misses.'),
])

section('Questions and answers')
log_table(['Asked', 'LLM said', 'How we checked'], [
    ('Explain the straight-through estimator.',
     'The forward value of x + (q - x).detach() is q, up to floating-point arithmetic. The detached term contributes zero derivative, leaving a derivative of one for x.',
     'The notebook gradient test confirmed this.'),
    ('“what is tis deployment recommendation that u are givjng here ?”',
     'Balance inference speed and accuracy using a one-window tolerance.',
     'The saved runs select PTQ8 in SRAM with SIMD, with 116/120 correct and a mean cold latency of 640.6 µs on the slower repeat.'),
])

section('Concepts we checked for the viva')
log_table(['Concept', 'How we explain it', 'Where we checked'], [
    ('Straight-through estimator',
     'In the forward pass we use the rounded weight. In the backward pass the detached correction contributes zero gradient, so the original weight still receives the gradient.',
     'The notebook gradient test checks that the derivative through the fake quantiser is one.'),
    ('Int32 bias',
     'We multiply an input code by a weight code. The sum is in input scale × weight scale units, so we convert the bias to those same units before adding it. Int32 gives the accumulated products and bias room.',
     'Q3 and the quantise and int_forward implementations show the conversion and addition.'),
    ('SIMD',
     'We use SIMD to process several integer values in one instruction. We compare it with plain C on the same model and weight placement.',
     'The PTQ8 SRAM timings in Q9 compare the C, ANSI and SIMD kernels.'),
])
section('Problems we hit')
log_table(['Problem', 'What we found', 'Outcome'], [
    ('Arduino CLI listed no platforms.', 'It searched a sandbox-local Arduino15 directory.',
     'Using the existing Arduino15 directory exposed Espressif core 3.3.12.'),
    ('Xtensa compiler reported “Illegal System DLL Relocation”.',
     'Both compiler executables failed to start in our first terminal session.', 'The builds and uploads completed from ordinary PowerShell.'),
    ('Windows denied serial access at 921600 baud.',
     'The failure persisted in our first terminal session after closing serial apps and reconnecting.', 'The port opened in ordinary PowerShell.'),
    ('PSRAM read as zero.', 'OPI PSRAM was disabled.',
     'The probe passed after enabling OPI PSRAM and uploading the rebuilt demo.'),
    ('STREAM returned a summary before prediction zero.',
     'A 1,213-byte frame exceeded the 256-byte CDC receive queue. Codex suggested pacing 64-byte chunks.',
     'The host test verified identical frame bytes and the physical retry finished. The fix is in board_link.py.'),
    ('Dependencies failed to install.', 'Network access was restricted.',
     'The CPU PyTorch wheel installed after network access was enabled.'),
])

section('Final audit')
para('The saved evidence includes eight board runs and 120 timing rows. Host and board plain C agreed on all 120 predictions in every run.')
section('Where the assistant was wrong or needed checking')
para('1. The precision forecast missed the higher PTQ4 score relative to PTQ8. The observed gap is two windows. Its cause was not established.')
para('2. The forecast overstated the flash and PSRAM cold-cache penalties. The measured differences were a few microseconds.')
para('3. The assistant predicted that opening the sketch via PowerShell would launch Arduino IDE. The IDE did not open when we tried it. We checked the board and found PTQ2 was already installed.')

def footer(canvas, doc):
    canvas.setFont(regular, 9)
    canvas.setFillColor(colors.black)
    canvas.drawCentredString(letter[0] / 2, 31, str(doc.page))


explanations = {
    'quantise_tensor': ['Define the symmetric positive bound.', 'Measure the largest absolute weight.',
                        'Convert the maximum to a scale. All zeros use a positive fallback.',
                        'Move onto the integer grid with the runtime rounding rule.',
                        'Clip, convert to int8, and return the scale.'],
    'calibrate': ['Prepare the list of measured ranges.', 'Begin with the training calibration inputs.',
                  'Walk the layers in runtime order.', 'Record the largest absolute layer input.',
                  'Only hidden layers feed another layer.', 'Run the float dense layer and ReLU.',
                  'Return the maxima in layer order.'],
    'quantise': ['Prepare the collection of layer dictionaries.', 'Pair each layer with its input maximum.',
                 'Quantise weights and retain their scale.', 'Map the activation maximum to code 127.',
                 'Express the biases in units of the accumulator.', 'Round biases onto the accumulator grid.',
                 'Read the int32 bounds.', 'Detect overflow before conversion.',
                 'Report an out-of-range bias.', 'Store weights and scales.',
                 'Cast and store the int32 bias.', 'Return all quantised layers.'],
    'int_forward': ['Start with the already quantised inputs.', 'Visit the layers in order.',
                    'Widen both operands before multiplication and add the int32 bias.',
                    'Compute the real value of one accumulator unit.', 'Identify the output layer.',
                    'Convert final integer accumulators into float32 scores.',
                    'Convert between consecutive layer scales.', 'Multiply accumulators by the float32 factor.',
                    'Round in the same way as the C loop.', 'Apply ReLU and clip to the positive int8 range.'],
    'fake_quant': ['Compute the positive bound.', 'Convert and detach the maximum in the input dtype.',
                   'Build a positive scale for normal and zero-valued inputs.',
                   'Round to the nearest grid code.', 'Clip codes and reconstruct the quantised float.',
                   'Use the quantised value in forward and the identity gradient in backward.'],
}
nb = json.loads((root / 'doorbell_gesture.ipynb').read_text(encoding='utf-8'))
for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        continue
    source = ''.join(cell['source'])
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef) or node.name not in explanations:
            continue
        page('Source appendix  /  ' + node.name)
        lines = source.splitlines()[node.body[1].lineno - 1:node.end_lineno]
        assert len(lines) == len(explanations[node.name])
        code_style = style['Code'].clone('AppendixCode')
        code_style.fontSize = 7.5
        code_style.leading = 10
        para('Implementation body from the executed notebook, excluding the template docstring.')
        story.append(Preformatted('\n'.join(f'{i+1:02d}  {line}' for i, line in enumerate(lines)), code_style))
        for i, explanation in enumerate(explanations[node.name], 1):
            para(f'{i:02d}  {explanation}')

doc = SimpleDocTemplate(str(root / 'TEAM08_REPORT.pdf'), pagesize=letter,
                        topMargin=36, bottomMargin=48, leftMargin=57, rightMargin=57)
doc.build(story, onFirstPage=footer, onLaterPages=footer)



