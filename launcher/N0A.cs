// N0A launchers. Built twice by build.ps1:
//   N0A_Studio.exe  (/define:STUDIO)  start the N0A Studio server and open the app window
//   N0A_Train.exe   (/define:TRAIN)   run the one-click training pipeline (resumable)
// Both expect the "aman0za" data folder next to the exe.
using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Threading;

static class N0A
{
    const int Port = 8780;
    const string Url = "http://127.0.0.1:8780";

    static int Main()
    {
        Console.OutputEncoding = System.Text.Encoding.UTF8;
        string root = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "aman0za");
        string py = Path.Combine(root, ".venv", "Scripts", "python.exe");
        if (!File.Exists(py))
        {
            Console.WriteLine("aman0za\\.venv が見つかりません: " + py);
            Pause();
            return 1;
        }
#if STUDIO
        Console.Title = "N0A Studio (このウィンドウを閉じるとサーバーが止まります)";
        if (PortOpen())
        {
            Console.WriteLine("N0A Studio は起動済みです。ウィンドウを開きます。");
            OpenApp();
            return 0;
        }
        var p = Start(py, "app\\studio\\server.py", root);
        for (int i = 0; i < 120 && !PortOpen() && !p.HasExited; i++) Thread.Sleep(500);
        if (!p.HasExited) OpenApp();
        p.WaitForExit();
        if (p.ExitCode != 0) Pause();
        return p.ExitCode;
#else
        Console.Title = "N0A Train";
        var p = Start(py, "app\\pipeline.py", root);
        p.WaitForExit();
        Pause();
        return p.ExitCode;
#endif
    }

    static Process Start(string py, string script, string root)
    {
        var si = new ProcessStartInfo(py, "\"" + Path.Combine(root, script) + "\"")
        {
            UseShellExecute = false,
            WorkingDirectory = root,
        };
        si.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        si.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
        return Process.Start(si);
    }

    static bool PortOpen()
    {
        try { using (var c = new TcpClient()) { c.Connect("127.0.0.1", Port); return true; } }
        catch { return false; }
    }

    static void OpenApp()
    {
        try { Process.Start(new ProcessStartInfo("msedge", "--app=" + Url) { UseShellExecute = true }); }
        catch { Process.Start(new ProcessStartInfo(Url) { UseShellExecute = true }); }
    }

    static void Pause()
    {
        Console.WriteLine();
        Console.WriteLine("何かキーを押すと閉じます…");
        try { Console.ReadKey(true); } catch { }
    }
}
