export interface BrandMarkProps {
  className?: string;
}

export function BrandMark({ className = "h-9 w-9" }: BrandMarkProps) {
  return (
    <svg
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      data-testid="brand-mark"
      className={className}
    >
      <defs>
        <linearGradient id="msBrandBg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#260c17" />
          <stop offset="100%" stopColor="#0b0408" />
        </linearGradient>
        <linearGradient id="msBrandOut" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#fcee0a" />
          <stop offset="45%" stopColor="#eef4f8" />
          <stop offset="100%" stopColor="#5ef6ff" />
        </linearGradient>
      </defs>

      <polygon
        points="2,2 38,2 38,31 31,38 2,38"
        fill="url(#msBrandBg)"
        stroke="#ff4d54"
        strokeWidth="1.8"
      />
      <rect x="2" y="2" width="36" height="2.4" fill="#5ef6ff" />

      <path d="M6 19.5 H11 M29 19.5 H34" stroke="#ff4d54" strokeOpacity="0.28" strokeWidth="1" />

      <path
        d="M11 11.5 L11 16.5 L20 22.5"
        stroke="#ff4d54"
        strokeWidth="3"
        strokeLinecap="square"
        strokeLinejoin="miter"
      />
      <path
        d="M29 11.5 L29 16.5 L20 22.5"
        stroke="#5ef6ff"
        strokeWidth="3"
        strokeLinecap="square"
        strokeLinejoin="miter"
      />
      <path
        d="M20 22.5 L20 32"
        stroke="url(#msBrandOut)"
        strokeWidth="3"
        strokeLinecap="square"
      />

      <rect x="8.5" y="8.5" width="5" height="5" fill="#ff4d54" />
      <rect x="26.5" y="8.5" width="5" height="5" fill="#5ef6ff" />

      <polygon
        points="20,17 25.5,22.5 20,28 14.5,22.5"
        fill="#fcee0a"
        stroke="#090508"
        strokeWidth="1.4"
      />
      <rect x="17.5" y="30" width="5" height="4.5" fill="#5ef6ff" />
    </svg>
  );
}
