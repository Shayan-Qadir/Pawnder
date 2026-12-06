/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        brand: {
          dark: '#161512',
          card: '#262421',
          accent: '#81b64c',
          accentHover: '#a3d160',
          border: '#363431',
        },
      },
    },
  },
  plugins: [],
};
