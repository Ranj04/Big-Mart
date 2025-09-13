import "./../styles/globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "Big Mart — Sales Forecasting",
  description: "Upload a CSV of items/outlets to get sales predictions.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <main className="container">{children}</main>
      </body>
    </html>
  );
}
