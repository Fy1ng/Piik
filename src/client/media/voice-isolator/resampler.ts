const FIR_LENGTH = 63;

function lowPassKernel(): Float64Array {
  const radius = (FIR_LENGTH - 1) / 2;
  const cutoff = .15;
  const taps = Float64Array.from({ length: FIR_LENGTH }, (_, index) => {
    const offset = index - radius;
    const sinc = offset === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * offset) / (Math.PI * offset);
    const window = .42 - .5 * Math.cos(Math.PI * index / radius) + .08 * Math.cos(2 * Math.PI * index / radius);
    return sinc * window;
  });
  const sum = taps.reduce((total, tap) => total + tap, 0);
  return taps.map(tap => tap / sum);
}

// The 48 kHz filter is used directly for decimation and split into three
// polyphase filters for interpolation. Both paths retain history across chunks.
const taps = lowPassKernel();
const phases = Array.from({ length: 3 }, (_, phase) => {
  const coefficients = taps.filter((_, index) => index % 3 === phase);
  const sum = coefficients.reduce((total, tap) => total + tap, 0);
  return coefficients.map(tap => tap / sum);
});

export const denoiserSampleRate = 16_000;

export class StreamingResampler {
  private readonly downByThree: boolean;
  private readonly upByThree: boolean;
  private readonly history: Float64Array;
  private readonly b: [number, number, number];
  private readonly a: [number, number];
  private write = 0;
  private phase = 0;
  private previous = 0;
  private z1 = 0;
  private z2 = 0;

  constructor(private readonly inputRate: number, private readonly outputRate: number) {
    this.downByThree = inputRate === 48_000 && outputRate === 16_000;
    this.upByThree = inputRate === 16_000 && outputRate === 48_000;
    this.history = new Float64Array(this.downByThree ? FIR_LENGTH : this.upByThree ? phases[0].length : 0);
    const rate = Math.min(inputRate, outputRate);
    const omega = 2 * Math.PI * .42 * rate / Math.max(inputRate, outputRate);
    const cosine = Math.cos(omega), alpha = Math.sin(omega) / Math.SQRT2;
    const b0 = (1 - cosine) / (2 * (1 + alpha));
    this.b = [b0, 2 * b0, b0];
    this.a = [-2 * cosine / (1 + alpha), (1 - alpha) / (1 + alpha)];
  }

  process(input: Float32Array): Float32Array<ArrayBuffer> {
    if (this.inputRate === this.outputRate) return input.slice();
    const output = new Float32Array(Math.floor((input.length * this.outputRate + this.phase) / this.inputRate));
    let position = 0;
    for (const sample of input) {
      if (this.history.length) {
        this.history[this.write] = sample;
        this.write = (this.write + 1) % this.history.length;
      }
      if (this.upByThree) {
        for (const phase of phases) {
          let sum = 0;
          for (let tap = 0; tap < phase.length; tap++) sum += phase[tap] * this.delay(tap);
          output[position++] = sum;
        }
        continue;
      }
      const current = !this.downByThree && this.inputRate > this.outputRate ? this.filter(sample) : sample;
      this.phase += this.outputRate;
      while (this.phase >= this.inputRate) {
        this.phase -= this.inputRate;
        if (this.downByThree) {
          const middle = (FIR_LENGTH - 1) / 2;
          let sum = taps[middle] * this.delay(middle);
          for (let tap = 0; tap < middle; tap++) sum += taps[tap] * (this.delay(tap) + this.delay(FIR_LENGTH - 1 - tap));
          output[position++] = sum;
        } else {
          const interpolated = current + (this.previous - current) * this.phase / this.outputRate;
          output[position++] = this.inputRate < this.outputRate ? this.filter(interpolated) : interpolated;
        }
      }
      this.previous = current;
    }
    return output;
  }

  private delay(samples: number): number {
    return this.history[(this.write - 1 - samples + this.history.length) % this.history.length];
  }

  private filter(sample: number): number {
    const output = this.b[0] * sample + this.z1;
    this.z1 = this.b[1] * sample - this.a[0] * output + this.z2;
    this.z2 = this.b[2] * sample - this.a[1] * output;
    return output;
  }
}
