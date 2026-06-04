class PCMProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    if (input.length >= 2) {
      const left = input[0];
      const right = input[1];
      const mono = new Float32Array(left.length);
      for (let i = 0; i < left.length; i += 1) {
        mono[i] = 0.5 * (left[i] + right[i]);
      }
      this.port.postMessage(mono);
    } else {
      this.port.postMessage(input[0]);
    }
    return true;
  }
}

registerProcessor("pcm-processor", PCMProcessor);
