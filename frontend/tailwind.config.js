/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{ts,tsx}",
    "!./src/__tests__/**",
    "!./src/test/**",
  ],
  theme: {
    extend: {
      colors: {
        canvas: "var(--bg-canvas)",
        surface: "var(--bg-surface)",
        paper: "var(--bg-canvas)",
        sand: "var(--bg-surface)",
        elevated: "var(--bg-elevated)",
        muted: "var(--bg-muted)",
        subtle: "var(--border-subtle)",
        strong: "var(--border-strong)",
        line: {
          DEFAULT: "var(--border-subtle)",
          strong: "var(--border-strong)",
        },
        ink: {
          DEFAULT: "var(--text-primary)",
          secondary: "var(--text-secondary)",
          muted: "var(--text-muted)",
        },
        sage: {
          DEFAULT: "var(--accent-primary)",
          soft: "var(--accent-primary-soft)",
        },
        warm: {
          DEFAULT: "var(--accent-warm)",
          soft: "var(--accent-warm-soft)",
        },
        terracotta: {
          DEFAULT: "var(--accent-terracotta)",
          soft: "var(--accent-terracotta-soft)",
        },
        vector: {
          DEFAULT: "var(--accent-vector)",
          soft: "var(--accent-vector-soft)",
        },
        highlight: {
          bg: "var(--highlight-line-bg)",
          border: "var(--highlight-line-border)",
        },
      },
      fontFamily: {
        sans: [
          '"Plus Jakarta Sans"',
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          '"Segoe UI"',
          "sans-serif",
        ],
        mono: [
          '"JetBrains Mono"',
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "Consolas",
          "monospace",
        ],
      },
    },
  },
  plugins: [],
};
