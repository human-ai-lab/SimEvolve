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
  }

  async start(tgtLang, srcLang, enableTts = false, ttsSpeaker = "default") {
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

    if (this.onerror) {
      this.socket.onerror = this.onerror;
    }
    if (this.onclose) {
      this.socket.onclose = this.onclose;
    }

    this.socket.onopen = () => {
      if (this.onopen) {
        this.onopen();
      }
      this.socket.send(JSON.stringify({
        target_lang: tgtLang,
        source_lang: srcLang,
        sample_rate: this.audioContext.sampleRate,
        enable_tts: Boolean(enableTts),
        tts_speaker: ttsSpeaker || "default",
      }));
    };

    this.socket.onmessage = (event) => {
      const serverMessage = JSON.parse(event.data);
      if (this.onservermessage) {
        this.onservermessage(serverMessage);
      }
    };

    await this.audioContext.audioWorklet.addModule("processor.js");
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
  }

  async stop() {
    this.disconnectAudio();
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ end_of_stream: true }));
    }
    if (this.audioContext) {
      await this.audioContext.close();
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
    this.disconnectAudio();
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ end_of_stream: true }));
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
    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }
  }

  socketOpen() {
    return this.socket !== null && this.socket.readyState === WebSocket.OPEN;
  }
}
