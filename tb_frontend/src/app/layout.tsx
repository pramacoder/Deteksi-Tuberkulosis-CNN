import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "PulmoTriage AI — Workstation Triage Respirasi Chest X-Ray",
  description:
    "Workstation skrining awal radiologi toraks 4-kelas (Normal, Tuberkulosis, Pneumonia, COVID-19) berbasis Two-Stage Lung Attention U-Net & M-GAP DenseNet121.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="id"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col bg-[#090A0C] text-[#F1F3F5] selection:bg-teal-500/30 selection:text-teal-100">
        {children}
      </body>
    </html>
  );
}
