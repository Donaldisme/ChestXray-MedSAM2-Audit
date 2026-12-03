/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        wt: "#26cc26",   // whole tumour  (green)
        tc: "#ffa600",   // tumour core   (orange)
        et: "#e61a1a",   // enhancing     (red)
      },
    },
  },
  plugins: [],
};
