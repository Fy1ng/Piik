import { describe, expect, it } from "vitest";
import { StreamingResampler } from "../src/client/media/voice-isolator/resampler";

const rms = (samples: Float32Array) => Math.sqrt(samples.reduce((sum, value) => sum + value ** 2, 0) / samples.length);
const tone = (rate: number, frequency: number) => Float32Array.from({ length: rate / 5 }, (_, i) => Math.sin(2 * Math.PI * i * frequency / rate));

describe("microphone sample-rate conversion", () => {
  it.each([[48_000, 16_000], [44_100, 16_000], [96_000, 16_000], [16_000, 48_000], [16_000, 44_100], [16_000, 96_000]])(
    "preserves phase, DC gain and finite output from %i to %i Hz", (inputRate, outputRate) => {
      const input = tone(inputRate, 1200);
      const expected = new StreamingResampler(inputRate, outputRate).process(input);
      const stream = new StreamingResampler(inputRate, outputRate);
      const output = new Float32Array(expected.length);
      let position = 0;
      for (let start = 0; start < input.length; start += 127) {
        const chunk = stream.process(input.subarray(start, start + 127));
        output.set(chunk, position);
        position += chunk.length;
      }
      expect(position).toBe(outputRate / 5);
      expect(output).toEqual(expected);
      expect(output.every(Number.isFinite)).toBe(true);
      expect(rms(output.subarray(500))).toBeGreaterThan(.65);
      const dc = new StreamingResampler(inputRate, outputRate).process(input.fill(.4));
      expect(dc.at(-1)).toBeCloseTo(.4, 5);
    });

  it.each([48_000, 44_100, 96_000])("attenuates out-of-band input before %i Hz decimation", rate => {
    const stopband = new StreamingResampler(rate, 16_000).process(tone(rate, 12_000)).subarray(500);
    const passband = new StreamingResampler(rate, 16_000).process(tone(rate, 1000)).subarray(500);
    expect(rms(stopband) / rms(passband)).toBeLessThan(rate === 48_000 ? .01 : .3);
  });
});
