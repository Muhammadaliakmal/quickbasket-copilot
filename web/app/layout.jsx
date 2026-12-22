import "./globals.css";

/** Page metadata for the QuickBasket customer chat (W1-W8). */
export const metadata = {
  title: "QuickBasket Customer Assistant",
  description: "Chat with the QuickBasket customer assistant.",
};

/** Phone-sized viewport so the chat works on mobile screens (W8). */
export const viewport = {
  width: "device-width",
  initialScale: 1,
};

/**
 * Root layout shared by every customer chat page.
 *
 * @param {{ children: React.ReactNode }} props page content to render.
 * @returns {JSX.Element} The HTML document shell.
 */
export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
