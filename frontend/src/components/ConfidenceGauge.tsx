import React from "react";

interface ConfidenceGaugeProps {
  value: number; // 0..1
}

export const ConfidenceGauge: React.FC<ConfidenceGaugeProps> = ({ value }) => {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  const radius = 42;
  const circumference = Math.PI * radius;
  const offset = circumference - (pct / 100) * circumference;

  const strokeColor =
    pct >= 80 ? "#22c55e" : pct >= 60 ? "#f59e0b" : "#ef4444";

  return (
    <div className="flex flex-col items-center justify-center">
      <svg width="112" height="68" viewBox="0 0 112 68">
        <path
          d="M 14 58 A 42 42 0 0 1 98 58"
          fill="none"
          stroke="#1e293b"
          strokeWidth="10"
          strokeLinecap="round"
        />
        <path
          d="M 14 58 A 42 42 0 0 1 98 58"
          fill="none"
          stroke={strokeColor}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
        />
        <text
          x="56"
          y="53"
          textAnchor="middle"
          className="fill-slate-100 text-lg font-bold"
        >
          {pct}%
        </text>
      </svg>
    </div>
  );
};
