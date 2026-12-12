(() => {
  const $ = id => document.getElementById(id);
  const video = $('video');
  const overlay = $('overlay');
  const draw = overlay.getContext('2d');
  const feed = $('feed');
  let objectUrl = null;
  let running = false;
  let stableSince = null;
  let previousGray = null;
  let checkCount = 0;
  let lastInferenceAt = -Infinity;
  let inferenceBusy = false;
  let lastUnsafe = null;
  let status = {state:'loading models'};
  let currentDetections = [];

  function log(message, tone='') {
    const row = document.createElement('div');
    row.className = 'event ' + tone;
    const at = document.createElement('time');
    at.textContent = new Date().toLocaleTimeString();
    row.append(at, document.createTextNode(message));
    feed.prepend(row);
    while (feed.children.length > 70) feed.lastElementChild.remove();
  }

  function setBadge(el, text, cls) { el.textContent = text; el.className = 'badge ' + cls; }

  function formatTime(seconds) {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return String(mins).padStart(2, '0') + ':' + String(secs).padStart(2, '0');
  }

  async function refreshStatus() {
    try {
      const response = await fetch('/api/status', {cache:'no-store'});
      status = await response.json();
      const ready = status.state === 'ready';
      setBadge($('connection'), ready ? 'LOCAL · GPU READY' : status.state.toUpperCase(), ready ? 'green-badge' : status.state === 'error' ? 'red-badge' : 'amber');
      $('detector-state').textContent = status.rf_detr || 'loading';
      $('dino-state').textContent = status.dinov2 || 'loading';
      $('detector-dot').className = 'dot ' + (ready ? 'green' : 'amber-dot');
      $('dino-dot').className = 'dot ' + (ready ? 'green' : 'amber-dot');
      $('inference-count').textContent = status.inference_calls ?? 0;
      $('dino-crop-count').textContent = status.dino_crops ?? 0;
      $('gpu-memory').textContent = status.gpu_allocated_mb == null ? '—' : status.gpu_allocated_mb.toFixed(0) + ' MB';
      $('gpu-name').textContent = status.gpu_name ? status.gpu_name : status.device ? 'Device: ' + status.device : (status.error || 'GPU memory allocated to this process');
      $('cpu-memory').textContent = (status.cpu_percent == null ? '—' : status.cpu_percent.toFixed(0) + '%') + ' / ' + (status.ram_mb == null ? '—' : status.ram_mb.toFixed(0) + ' MB');
      if (!ready && status.state === 'error') {
        $('reason').textContent = 'Model load failed: ' + status.error;
        log('Local model load failed: ' + status.error, 'error');
      }
    } catch (error) {
      setBadge($('connection'), 'BACKEND OFFLINE', 'red-badge');
    }
  }

  function getFrameFeatures() {
    const width = 160;
    const height = 90;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d', {willReadFrequently:true});
    context.drawImage(video, 0, 0, width, height);
    const pixels = context.getImageData(0, 0, width, height).data;
    const gray = new Uint8Array(width * height);
    for (let i = 0, j = 0; i < pixels.length; i += 4, j++) gray[j] = (pixels[i] * 77 + pixels[i+1] * 150 + pixels[i+2] * 29) >> 8;
    let motion = 0, focus = 0;
    if (previousGray) {
      let changed = 0, laplace = 0, samples = 0;
      for (let y = 1; y < height - 1; y += 2) for (let x = 1; x < width - 1; x += 2) {
        const i = y * width + x;
        changed += Math.abs(gray[i] - previousGray[i]) > 20;
        laplace += Math.abs(4 * gray[i] - gray[i-1] - gray[i+1] - gray[i-width] - gray[i+width]);
        samples++;
      }
      motion = changed / Math.max(samples, 1);
      focus = laplace / Math.max(samples, 1);
    }
    previousGray = gray;
    return {motion, focus, first: checkCount === 0};
  }

  function resizedFrame() {
    const scale = Math.min(1, 960 / video.videoWidth, 960 / video.videoHeight);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.88);
  }

  function drawBoxes(detections) {
    currentDetections = detections || [];
    const rect = video.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    overlay.width = Math.max(1, Math.round(rect.width * dpr));
    overlay.height = Math.max(1, Math.round(rect.height * dpr));
    draw.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw.clearRect(0, 0, rect.width, rect.height);
    if (!video.videoWidth || !video.videoHeight) return;
    const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
    const offsetX = (rect.width - video.videoWidth * scale) / 2;
    const offsetY = (rect.height - video.videoHeight * scale) / 2;
    for (const detection of currentDetections) {
      const [x1, y1, x2, y2] = detection.bbox;
      const x = offsetX + x1 * video.videoWidth * scale;
      const y = offsetY + y1 * video.videoHeight * scale;
      const w = (x2 - x1) * video.videoWidth * scale;
      const h = (y2 - y1) * video.videoHeight * scale;
      draw.lineWidth = 2;
      draw.strokeStyle = '#24d28f';
      draw.strokeRect(x, y, w, h);
      draw.fillStyle = '#087a55';
      const label = 'product · ' + Math.round(detection.detector_confidence * 100) + '%';
      const labelWidth = Math.min(rect.width - 8, draw.measureText(label).width + 12);
      draw.fillRect(x, Math.max(0, y - 20), labelWidth, 19);
      draw.fillStyle = '#fff';
      draw.font = '12px system-ui';
      draw.fillText(label, x + 5, Math.max(13, y - 6), labelWidth - 8);
    }
    $('box-count').textContent = currentDetections.length + ' detections';
  }

  function renderProducts(result) {
    const host = $('products');
    host.replaceChildren();
    $('product-caption').textContent = 'Latest valid frame at ' + Number(result.video_timestamp).toFixed(1) + 's · ' + result.latency_ms.toFixed(0) + ' ms inference';
    if (!result.detections.length) {
      const empty = document.createElement('div');
      empty.className = 'empty-row';
      empty.textContent = 'No product boxes in this sampled frame. This does not mean the shelf is empty.';
      host.append(empty);
      return;
    }
    result.detections.slice(0, 16).forEach((item, index) => {
      const row = document.createElement('div');
      row.className = 'product';
      const tile = document.createElement('div');
      tile.className = 'product-id';
      tile.textContent = String(index + 1).padStart(2, '0');
      const details = document.createElement('div');
      const name = document.createElement('b');
      name.textContent = item.dino_candidate || 'No DINO candidate';
      const sub = document.createElement('small');
      sub.textContent = 'Detected product · identity unverified';
      details.append(name, sub);
      const score = document.createElement('div');
      score.className = 'score';
      score.textContent = Math.round(item.detector_confidence * 100) + '% detector';
      if (item.dino_similarity != null) {
        const similarity = document.createElement('small');
        similarity.textContent = 'cosine ' + item.dino_similarity.toFixed(3);
        score.append(document.createElement('br'), similarity);
      }
      row.append(tile, details, score);
      host.append(row);
    });
    const hidden = Math.max(0, result.detections.length - 16);
    if (hidden) {
      const more = document.createElement('div');
      more.className = 'empty-row';
      more.textContent = '+ ' + hidden + ' more detections in this frame';
      host.append(more);
    }
  }

  function clearCurrentResult(message) {
    drawBoxes([]);
    $('box-count').textContent = 'held';
    $('product-caption').textContent = 'Current model output is held';
    $('products').replaceChildren();
    const empty = document.createElement('div');
    empty.className = 'empty-row';
    empty.textContent = message;
    $('products').append(empty);
  }

  async function inferFrame(timestamp) {
    if (inferenceBusy || !status || status.state !== 'ready') return;
    inferenceBusy = true;
    lastInferenceAt = timestamp;
    try {
      const response = await fetch('/api/predict', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({image:resizedFrame(), timestamp})
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Inference failed');
      if (!running || Math.abs(video.currentTime - timestamp) > 2.0) {
        log('Discarded a delayed model result because the video moved on.');
        return;
      }
      drawBoxes(result.detections);
      renderProducts(result);
      $('state').textContent = 'MODEL OBSERVED';
      $('state').className = 'badge green-badge';
      $('reason').textContent = result.detections.length + ' product regions detected. DINOv2 compared each crop with the loaded RPC reference gallery; all IDs remain unverified for RW-RL.';
      $('alert-text').textContent = 'Observed ' + result.detections.length + ' package regions in the last sample. A stock alert is held because this RPC gallery is not the matching catalog and no verified zone plan is bound.';
      log('GPU frame inference finished in ' + result.latency_ms.toFixed(0) + ' ms: RF-DETR found ' + result.raw_detector_count + ' raw boxes; DINOv2 compared ' + result.detections.length + ' product crops. No stock alert emitted.');
    } catch (error) {
      $('state').textContent = 'MODEL ERROR';
      $('state').className = 'badge red-badge';
      $('reason').textContent = error.message;
      log('GPU/DINO inference failed: ' + error.message, 'error');
    } finally {
      inferenceBusy = false;
    }
  }

  async function checkLoop() {
    if (!running || video.paused || video.ended) return;
    try {
      const {motion, focus, first} = getFrameFeatures();
      checkCount++;
      $('frame-count').textContent = checkCount;
      const now = video.currentTime;
      $('video-time').textContent = formatTime(now);
      const unsafe = !first && (motion > 0.22 || (focus > 0 && focus < 1.3));
      if (unsafe) {
        stableSince = null;
        $('timer').textContent = '0.0';
        $('timer-bar').style.width = '0%';
        $('state').textContent = 'UNKNOWN';
        $('state').className = 'badge amber';
        $('reason').textContent = 'Motion or blur is high (motion ' + (motion * 100).toFixed(1) + '%). Model observation waits until the six-second stable-frame gate clears.';
        clearCurrentResult('Unknown view: current product hypotheses are cleared. Previous detections are not carried into this frame.');
        if (lastUnsafe !== true) log('Frame gate closed. Unknown view; motion ' + (motion * 100).toFixed(1) + '%, focus estimate ' + focus.toFixed(1) + '. Scheduler paused model calls.');
        lastUnsafe = true;
      } else {
        if (stableSince == null) stableSince = now;
        const elapsed = Math.max(0, now - stableSince);
        $('timer').textContent = elapsed.toFixed(1);
        $('timer-bar').style.width = Math.min(100, elapsed / 6 * 100) + '%';
        if (elapsed < 6) {
          $('state').textContent = 'SETTLING';
          $('state').className = 'badge amber';
          $('reason').textContent = 'Stable-frame estimate ' + (elapsed / 6 * 100).toFixed(0) + '%. Scheduler holds DINO and RF-DETR until six seconds.';
        } else if (status.state !== 'ready') {
          $('state').textContent = status.state === 'error' ? 'MODELS UNAVAILABLE' : 'LOADING MODELS';
          $('state').className = 'badge amber';
          $('reason').textContent = status.error || 'Loading the local RF-DETR and DINOv2 weights onto the GPU.';
        } else {
          if (lastUnsafe !== false) log('Six-second frame gate passed. Scheduler is sampling one frame per second on the GPU.');
          $('state').textContent = 'GPU REVIEW ACTIVE';
          $('state').className = 'badge green-badge';
          $('reason').textContent = 'Stable-frame timer passed. Running RF-DETR detection and DINOv2 retrieval at up to 1 frame per second.';
          if (now - lastInferenceAt >= 1 && !inferenceBusy) inferFrame(now);
        }
        lastUnsafe = false;
      }
    } catch (error) {
      $('state').textContent = 'UNKNOWN';
      $('state').className = 'badge amber';
      $('reason').textContent = 'Frame read failed: ' + error.message;
      stableSince = null;
      clearCurrentResult('Replay paused: no current product observation.');
      log('Frame read failed; scheduler holds inference.', 'error');
    }
    window.setTimeout(checkLoop, 500);
  }

  $('file').addEventListener('change', async () => {
    const file = $('file').files[0];
    if (!file) return;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    video.src = objectUrl;
    $('empty').hidden = true;
    $('start').disabled = false;
    $('filename').textContent = file.name + ' · ' + (file.size / 1024 / 1024).toFixed(1) + ' MB';
    $('state').textContent = 'UPLOADING';
    $('state').className = 'badge amber';
    log('Saving selected video to the local dashboard workspace.');
    try {
      const response = await fetch('/upload', {method:'POST', headers:{'X-File-Name':file.name}, body:file});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Upload failed');
      log('Local backend saved ' + result.size.toLocaleString() + ' bytes for video replay.');
    } catch (error) {
      log('Local backend upload failed: ' + error.message, 'error');
    }
  });

  $('start').addEventListener('click', async () => {
    if (!video.src) return;
    running = true;
    stableSince = null;
    previousGray = null;
    checkCount = 0;
    lastInferenceAt = -Infinity;
    drawBoxes([]);
    $('products').innerHTML = '<div class="empty-row">Waiting for six stable seconds before model inference.</div>';
    $('start').disabled = true;
    $('pause').disabled = false;
    log('Video replay started. Fast motion is held; GPU models run after the stable-frame gate.');
    try { await video.play(); checkLoop(); }
    catch (error) { running = false; $('reason').textContent = 'Browser could not play this file: ' + error.message; }
  });

  $('pause').addEventListener('click', () => {
    if (video.paused) {
      video.play().then(() => { running = true; stableSince = null; previousGray = null; checkLoop(); }).catch(error => log(error.message, 'error'));
      $('pause').textContent = 'Pause';
      log('Replay resumed; stable-frame timer starts over.');
    } else {
      video.pause();
      running = false;
      stableSince = null;
      $('pause').textContent = 'Resume';
      $('state').textContent = 'PAUSED · UNKNOWN';
      $('state').className = 'badge amber';
      $('reason').textContent = 'Video is paused. The scheduler is not evaluating frames.';
      log('Replay paused. No new inference requests will be sent.');
    }
  });

  video.addEventListener('timeupdate', () => $('video-time').textContent = formatTime(video.currentTime));
  video.addEventListener('play', () => { if (running) $('pause').textContent = 'Pause'; });
  video.addEventListener('pause', () => { if (running && !video.ended) running = false; });
  video.addEventListener('ended', () => { running = false; clearCurrentResult('Replay ended: the last frame is not a current stock observation.'); $('state').textContent = 'REPLAY ENDED'; $('state').className = 'badge dark'; log('Video ended. No verified SKU stock alert was produced.'); });
  window.addEventListener('resize', () => drawBoxes(currentDetections));
  setInterval(refreshStatus, 1000);
  refreshStatus();
  log('Connecting to local model server. RF-DETR / DINOv2 status will update when weights finish loading.');
})();
