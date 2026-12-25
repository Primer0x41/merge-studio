import { StudioSlider, type StudioSliderProps } from "./ui/StudioSlider.tsx";

export type PrecisionSliderProps = StudioSliderProps;

export function PrecisionSlider(props: PrecisionSliderProps) {
  return <StudioSlider {...props} />;
}
