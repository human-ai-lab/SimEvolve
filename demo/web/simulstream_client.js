function float32ToInt16(float32) {
  const int16 = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, float32[i]));
    int16[i] = sample < 0 ? sample * 32768 : sample * 32767;
  }
  return int16;
}

export class SimulStreamClient {
  constructor(url) {
    this.url = url;
    this.socket = null;
    this.audioContext = null;
    this.streamSource = null;
    this.processorNode = null;
    this.stream = null;
    this.onopen = null;
    this.onerror = null;
    this.onclose = null;
    this.onservermessage = null;
    this.metricQueue = [];
    this.abortRequested = false;
    this.pingInterval = null;
    this.pingSequence = 0;
  }

  async start(
    tgtLang,
    srcLang,
    enableTts = false,
    ttsSpeaker = "default",
    ttsSessionId = "",
    beforeConnect = null,
  ) {
    this.abortRequested = false;
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    const [audioTrack] = this.stream.getAudioTracks();
    if (audioTrack) {
      console.info("Microphone settings:", audioTrack.getSettings());
    }
    this.audioContext = new (window.AudioContext || window.webkitAudioContext)();
    this.streamSource = this.audioContext.createMediaStreamSource(this.stream);
    this.socket = new WebSocket(this.url);

    this.socket.onerror = (event) => {
      if (this.onerror) this.onerror(event);
    };
    this.socket.onclose = (event) => {
      this.stopNetworkPings();
      if (this.onclose) this.onclose(event);
    };
    this.socket.onopen = () => {
      if (this.onopen) this.onopen();
      this.socket.send(JSON.stringify({
        target_lang: tgtLang,
        source_lang: srcLang,
        sample_rate: this.audioContext.sampleRate,
        enable_tts: Boolean(enableTts),
        tts_speaker: ttsSpeaker || "default",
        tts_session_id: ttsSessionId || "",
      }));
      this.flushFrontendMetrics();
      this.startNetworkPings();
    };
    this.socket.onmessage = (event) => {
      if (typeof event.data !== "string") return;
      const browserReceiveWallTimeMs = Date.now();
      const browserReceivePerfMs = performance.now();
      const serverMessage = JSON.parse(event.data);
      if (serverMessage.client_pong) {
        this.reportNetworkPongMetric(serverMessage.client_pong, browserReceiveWallTimeMs, browserReceivePerfMs);
        return;
      }
      serverMessage.browser_receive_wall_time_ms = browserReceiveWallTimeMs;
      serverMessage.browser_receive_perf_ms = browserReceivePerfMs;
      this.reportTextReceiveMetric(serverMessage, browserReceiveWallTimeMs, browserReceivePerfMs);
      if (this.onservermessage) {
        this.onservermessage(serverMessage);
      }
    };

    await this.audioContext.audioWorklet.addModule("processor.js");
    if (beforeConnect) {
      beforeConnect(this.audioContext);
    }
    this.processorNode = new AudioWorkletNode(this.audioContext, "pcm-processor");
    this.streamSource.connect(this.processorNode);

    this.processorNode.port.onmessage = (event) => {
      if (
        event.data.length > 0
        && this.socket
        && this.socket.readyState === WebSocket.OPEN
      ) {
        this.socket.send(float32ToInt16(event.data).buffer);
      }
    };
    this.sendFrontendMetric({ event: "microphone_audio_started" });
  }

  reportTextReceiveMetric(serverMessage, browserReceiveWallTimeMs, browserReceivePerfMs) {
    const added = serverMessage.new || "";
    const deleted = serverMessage.deleted || "";
    if (!added && !deleted && !serverMessage.segment_end) {
      return;
    }
    const serverSendWallTimeMs = Number(serverMessage.server_send_wall_time_ms || 0);
    this.sendFrontendMetric({
      event: "text_message_received",
      text_message_id: serverMessage.text_message_id || null,
      new_chars: added.length,
      deleted_chars: deleted.length,
      segment_end: Boolean(serverMessage.segment_end),
      processed_audio_seconds: serverMessage.processed_audio_seconds ?? null,
      server_send_wall_time_ms: serverSendWallTimeMs || null,
      server_send_perf_ms: serverMessage.server_send_perf_ms || null,
      browser_receive_wall_time_ms: browserReceiveWallTimeMs,
      browser_receive_perf_ms: browserReceivePerfMs,
      server_to_browser_wall_ms: serverSendWallTimeMs ? browserReceiveWallTimeMs - serverSendWallTimeMs : null,
    });
  }

  startNetworkPings() {
    this.stopNetworkPings();
    this.sendNetworkPing();
    this.pingInterval = window.setInterval(() => this.sendNetworkPing(), 2000);
  }

  stopNetworkPings() {
    if (this.pingInterval) {
      window.clearInterval(this.pingInterval);
      this.pingInterval = null;
    }
  }

  sendNetworkPing() {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return;
    this.pingSequence += 1;
    this.socket.send(JSON.stringify({
      client_ping: {
        ping_id: `${Date.now()}-${this.pingSequence}`,
        client_send_wall_time_ms: Date.now(),
        client_send_perf_ms: performance.now(),
      },
    }));
  }

  reportNetworkPongMetric(pong, browserReceiveWallTimeMs, browserReceivePerfMs) {
    const clientSendPerfMs = Number(pong.client_send_perf_ms || 0);
    const clientSendWallTimeMs = Number(pong.client_send_wall_time_ms || 0);
    const rttMs = clientSendPerfMs ? browserReceivePerfMs - clientSendPerfMs : null;
    const estimatedOneWayMs = rttMs == null ? null : rttMs / 2;
    const serverReceiveWallTimeMs = Number(pong.server_receive_wall_time_ms || 0);
    const clockOffsetMs = clientSendWallTimeMs && serverReceiveWallTimeMs && rttMs != null
      ? serverReceiveWallTimeMs - (clientSendWallTimeMs + estimatedOneWayMs)
      : null;
    this.sendFrontendMetric({
      event: "network_rtt",
      ping_id: pong.ping_id || null,
      client_send_wall_time_ms: clientSendWallTimeMs || null,
      client_send_perf_ms: clientSendPerfMs || null,
      browser_receive_wall_time_ms: browserReceiveWallTimeMs,
      browser_receive_perf_ms: browserReceivePerfMs,
      server_receive_wall_time_ms: pong.server_receive_wall_time_ms || null,
      server_send_wall_time_ms: pong.server_send_wall_time_ms || null,
      rtt_ms: rttMs,
      estimated_one_way_ms: estimatedOneWayMs,
      estimated_client_server_clock_offset_ms: clockOffsetMs,
    });
  }

  sendFrontendMetric(metric) {
    const payload = {
      ...metric,
      perf_now_ms: performance.now(),
      wall_time_ms: Date.now(),
    };
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ frontend_metrics: payload }));
    } else {
      this.metricQueue.push(payload);
    }
  }

  flushFrontendMetrics() {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN || this.metricQueue.length === 0) {
      return;
    }
    const metrics = this.metricQueue.splice(0, this.metricQueue.length);
    this.socket.send(JSON.stringify({ frontend_metrics: metrics }));
  }

  async stop() {
    this.abortRequested = true;
    this.stopNetworkPings();
    this.disconnectAudio();
    this.sendFrontendMetric({ event: "abort_stream_requested" });
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ abort_stream: true }));
    }
    if (this.audioContext) {
      await this.audioContext.close().catch(() => {});
      this.audioContext = null;
    }
  }

  disconnectAudio() {
    if (this.processorNode) {
      this.processorNode.disconnect();
      this.processorNode = null;
    }
    if (this.streamSource) {
      this.streamSource.disconnect();
      this.streamSource = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
  }

  shutdown() {
    this.abortRequested = true;
    this.stopNetworkPings();
    this.disconnectAudio();
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ abort_stream: true }));
      this.socket.close(1001, "Page closed");
    } else if (this.socket) {
      this.socket.close();
    }
    this.socket = null;
    if (this.audioContext) {
      this.audioContext.close().catch(() => {});
      this.audioContext = null;
    }
  }

  clearContext() {
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ clear_context: true }));
    }
  }

  closeSocket() {
    this.stopNetworkPings();
    if (this.socket) {
      if (this.abortRequested && this.socket.readyState === WebSocket.OPEN) {
        this.socket.send(JSON.stringify({ abort_stream: true }));
      }
      this.socket.close();
      this.socket = null;
    }
  }

  socketOpen() {
    return this.socket !== null && this.socket.readyState === WebSocket.OPEN;
  }
}
