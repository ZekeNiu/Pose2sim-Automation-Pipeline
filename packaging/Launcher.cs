// Compile as a GUI executable with the Windows .NET Framework 4.x C# compiler.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("动衡 · 家庭生物力学实验室")]
[assembly: System.Reflection.AssemblyProduct("MotionLab")]

internal static class Launcher
{
    private const string Title = "动衡 · 家庭生物力学实验室";
    private static readonly string Home = Path.GetFullPath(AppDomain.CurrentDomain.BaseDirectory);
    private static readonly string UserDir = Path.Combine(
        Environment.GetEnvironmentVariable("LOCALAPPDATA") ??
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "MotionLab");
    private static readonly string Preference = Path.Combine(UserDir, "workspace.txt");
    private static readonly string Log = Path.Combine(UserDir, "launch.log");
    private static readonly UTF8Encoding Utf8 = new UTF8Encoding(false);
    private static readonly object LogLock = new object();

    private static void WriteLog(string line)
    {
        if (String.IsNullOrEmpty(line)) return;
        lock (LogLock)
        {
            try { File.AppendAllText(Log, line + Environment.NewLine, Utf8); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    // Called only by setup. The digest is compiled into the launcher for this build.
    private static void Extract(string archive)
    {
        using (FileStream stream = File.OpenRead(archive))
        using (SHA256 hash = SHA256.Create())
        {
            if (!String.Equals(BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", ""),
                               Payload.Digest, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("运行时文件损坏，请重新获取安装包。");
            stream.Position = 0;
            using (ZipArchive zip = new ZipArchive(stream, ZipArchiveMode.Read))
            {
                foreach (ZipArchiveEntry item in zip.Entries)
                {
                    string target = Path.GetFullPath(Path.Combine(Home, item.FullName));
                    if (!target.StartsWith(Home, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("安装文件名无效。");
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    using (FileStream output = new FileStream(target, FileMode.CreateNew))
                    using (Stream source = item.Open()) source.CopyTo(output);
                }
            }
        }
    }

    private static string AskWorkspace(string current)
    {
        using (Form form = new Form())
        {
            form.Text = Title;
            form.Font = new Font("Microsoft YaHei UI", 10);
            form.AutoScaleMode = AutoScaleMode.Dpi;
            form.ClientSize = new Size(560, 230);
            form.FormBorderStyle = FormBorderStyle.FixedDialog;
            form.MaximizeBox = form.MinimizeBox = false;
            form.StartPosition = FormStartPosition.CenterScreen;
            form.Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            form.Controls.Add(new Label {
                Text = "选择数据目录", AutoSize = true, Location = new Point(24, 20),
                Font = new Font(form.Font.FontFamily, 14, FontStyle.Bold)
            });
            form.Controls.Add(new Label {
                Text = "新建工作区或选择包含 projects 和 outputs 的旧目录。\n视频、标定和报告保存在这里，卸载程序时会保留。",
                Location = new Point(25, 64), Size = new Size(510, 52)
            });
            TextBox input = new TextBox { Text = current, Location = new Point(28, 123), Width = 408 };
            Button browse = new Button { Text = "浏览…", Location = new Point(446, 120), Size = new Size(86, 32) };
            browse.Click += delegate {
                using (FolderBrowserDialog dialog = new FolderBrowserDialog())
                {
                    dialog.Description = "选择工作区根目录";
                    dialog.SelectedPath = input.Text;
                    if (dialog.ShowDialog(form) == DialogResult.OK) input.Text = dialog.SelectedPath;
                }
            };
            Button cancel = new Button { Text = "取消", Location = new Point(330, 175),
                Size = new Size(82, 34), DialogResult = DialogResult.Cancel };
            Button ok = new Button { Text = "保存并打开", Location = new Point(422, 175),
                Size = new Size(110, 34), DialogResult = DialogResult.OK };
            form.Controls.AddRange(new Control[] { input, browse, cancel, ok });
            form.AcceptButton = ok;
            form.CancelButton = cancel;
            while (form.ShowDialog() == DialogResult.OK)
            {
                try { return CheckWorkspace(input.Text); }
                catch (Exception e) { MessageBox.Show(e.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Warning); }
            }
        }
        return null;
    }

    private static string CheckWorkspace(string path)
    {
        path = path.Trim().Trim('"');
        if (!Path.IsPathRooted(path) || Path.GetPathRoot(path).Length < 3)
            throw new ArgumentException("请输入完整的数据目录路径。");
        path = Path.GetFullPath(path);
        if ((path.TrimEnd('\\') + "\\").StartsWith(Home, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("请将工作区放在应用安装目录外。");
        Directory.CreateDirectory(path);
        using (new FileStream(Path.Combine(path, Path.GetRandomFileName()), FileMode.CreateNew,
                              FileAccess.Write, FileShare.None, 1, FileOptions.DeleteOnClose)) { }
        return path;
    }

    private static string Workspace(bool choose)
    {
        string forced = Environment.GetEnvironmentVariable("POSE2SIM_WORKSPACE");
        if (!choose && !String.IsNullOrWhiteSpace(forced)) return CheckWorkspace(forced);
        string saved = File.Exists(Preference) ? File.ReadAllText(Preference, Utf8).Trim() : "";
        if (!choose && Directory.Exists(saved)) return CheckWorkspace(saved);
        string fallback = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "MotionLab");
        string result = AskWorkspace(String.IsNullOrWhiteSpace(saved) ? fallback : saved);
        if (result != null) File.WriteAllText(Preference, result, Utf8);
        return result;
    }

    private static int RunDesktop(string workspace, bool check)
    {
        string runtime = Path.Combine(Home, "runtime");
        string python = Path.Combine(runtime, "python.exe");
        string pythonw = Path.Combine(runtime, "pythonw.exe");
        foreach (string component in new string[] {
            "python.exe", "pythonw.exe", "python311.dll", "vcruntime140.dll", "vcruntime140_1.dll",
            "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll" })
        {
            if (!File.Exists(Path.Combine(runtime, component)))
                throw new FileNotFoundException("应用组件缺失：" + component + "。请关闭程序后重新安装动衡。");
        }
        ProcessStartInfo info = new ProcessStartInfo {
            FileName = check ? python : pythonw,
            Arguments = check ? "-B -s -m verify_install" : "-B -s -m pose2sim_pipeline_gui.desktop",
            WorkingDirectory = Home,
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Utf8, StandardErrorEncoding = Utf8
        };
        var env = info.EnvironmentVariables;
        foreach (string key in new string[] { "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX",
            "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QML2_IMPORT_PATH", "TCL_LIBRARY", "TK_LIBRARY" })
            env.Remove(key);
        env["POSE2SIM_INSTALL_ROOT"] = Home.TrimEnd('\\');
        env["POSE2SIM_GUI_PYTHON"] = python;
        env["POSE2SIM_WORKSPACE"] = workspace;
        env["PYTHONNOUSERSITE"] = "1";
        env["PYTHONDONTWRITEBYTECODE"] = "1";
        env["PYTHONUTF8"] = "1";
        env["PYTHONIOENCODING"] = "utf-8";
        env["PATH"] = String.Join(";", new string[] {
            Path.Combine(Home, "bin"), runtime, Path.Combine(runtime, "DLLs"),
            Path.Combine(runtime, "Lib", "opensim"), Path.Combine(runtime, "Lib", "site-packages", "PySide6"),
            env["PATH"] });
        using (Process child = new Process())
        {
            child.StartInfo = info;
            child.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) { WriteLog(e.Data); };
            child.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) { WriteLog(e.Data); };
            child.Start();
            child.BeginOutputReadLine();
            child.BeginErrorReadLine();
            child.WaitForExit();
            if (child.ExitCode == unchecked((int)0xC0000135) || child.ExitCode == unchecked((int)0xC0000139))
                throw new Exception("Windows 无法加载所需动态库。请核对安装文件，并按安装说明修复微软 Visual C++ v14 x64 运行库。");
            return child.ExitCode;
        }
    }

    [STAThread]
    public static int Main(string[] args)
    {
        bool check = Array.IndexOf(args, "--check") >= 0;
        bool extract = args.Length == 2 && args[0] == "--install-runtime";
        try
        {
            Directory.CreateDirectory(UserDir);
            if (extract) { Extract(args[1]); return 0; }
            Application.EnableVisualStyles();
            string workspace = check && String.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("POSE2SIM_WORKSPACE"))
                ? UserDir : Workspace(Array.IndexOf(args, "--choose-workspace") >= 0);
            if (workspace == null) return 0;
            File.WriteAllText(Log, DateTime.Now.ToString("s") + Environment.NewLine, Utf8);
            int result = RunDesktop(workspace, check);
            if (result != 0 && !check) throw new Exception("程序异常退出，代码为 " + result + "。");
            return result;
        }
        catch (Exception ex)
        {
            WriteLog(ex.ToString());
            if (!check && !extract)
                MessageBox.Show(ex.Message + "\n\n详细日志\n" + Log, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
