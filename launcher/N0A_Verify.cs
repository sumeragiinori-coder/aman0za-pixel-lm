// N0A_Verify.exe - start / resume the night verification by hand (for example after a
// reboot). Clears the stop flag and runs app\experiments\autorun.ps1, which starts the
// runner, the progress watcher and the control server if they are not running.
// The GPU is still used only from 23:00 to 07:00.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

class N0AVerify
{
    [STAThread]
    static int Main()
    {
        string root = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "aman0za");
        string exp = Path.Combine(root, "app", "experiments");
        string stop = Path.Combine(exp, "results", "STOP");
        string ps1 = Path.Combine(exp, "autorun.ps1");
        if (!File.Exists(ps1)) { MessageBox.Show("autorun.ps1 が見つかりません:\n" + ps1, "N0A 検証"); return 1; }
        try { if (File.Exists(stop)) File.Delete(stop); } catch { }
        var si = new ProcessStartInfo("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"" + ps1 + "\"")
        { UseShellExecute = false, CreateNoWindow = true };
        var p = Process.Start(si);
        p.WaitForExit(120000);
        int h = DateTime.Now.Hour;
        string when = (h >= 23 || h < 7) ? "夜間なので、すぐに学習が始まります。" : "GPU を使うのは23時から7時なので、23時に自動で学習が始まります。";
        var r = MessageBox.Show("検証を開始(再開)しました。\n" + when + "\n\n進捗ページを開きますか?", "N0A 検証", MessageBoxButtons.YesNo, MessageBoxIcon.Information);
        if (r == DialogResult.Yes)
        {
            try { Process.Start(new ProcessStartInfo("http://127.0.0.1:8765/n0a") { UseShellExecute = true }); } catch { }
        }
        return 0;
    }
}
