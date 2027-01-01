"""Process-scoped, local-only Windows access point for ordinary Wi-Fi clients.

Uses Microsoft's Wi-Fi Direct legacy AP interface, not Internet Connection Sharing.
The child owns its publisher and client handles. The anonymous control pipe is
also its lifetime signal, including on an unexpected desktop process exit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import queue
import secrets
import subprocess
import threading
import time


@dataclass(frozen=True)
class Access:
    host: str
    ssid: str
    passphrase: str = field(repr=False)


# Windows PowerShell 5.1 cannot subscribe to WinRT events with Register-ObjectEvent.
# Compile the static listener against Windows' own metadata. Credentials are read
# only by the resulting method, never interpolated into code or process arguments.
_HELPER = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$md = "$env:windir\System32\WinMetadata"
$fx = [System.Runtime.InteropServices.RuntimeEnvironment]::GetRuntimeDirectory()
$src = @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Threading;
using Windows.Devices.WiFiDirect;
using Windows.Foundation;
using Windows.Security.Credentials;

public class LocalCaptureNetwork {
    static readonly List<WiFiDirectDevice> clients = new List<WiFiDirectDevice>();
    static readonly ManualResetEvent done = new ManualResetEvent(false);

    // A WinRT connection request must be accepted and the device held alive.
    static void Join(WiFiDirectConnectionListener sender, WiFiDirectConnectionRequestedEventArgs args) {
        try {
            var request = args.GetConnectionRequest();
            var op = WiFiDirectDevice.FromIdAsync(request.DeviceInformation.Id);
            op.Completed = (task, status) => {
                try {
                    if (status != AsyncStatus.Completed) return;
                    var device = task.GetResults();
                    if (device == null) return;
                    lock (clients) {
                        if (done.WaitOne(0)) { device.Dispose(); return; }
                        clients.Add(device);
                        device.ConnectionStatusChanged += (peer, ev) => {
                            try {
                                if (peer.ConnectionStatus != WiFiDirectConnectionStatus.Disconnected) return;
                            } catch { } // The peer can disappear before the callback executes.
                            lock (clients) clients.Remove(peer);
                            try { peer.Dispose(); } catch { }
                        };
                    }
                } catch { } // A departing client must not stop other connections.
                finally { try { request.Dispose(); } catch { } }
            };
        } catch { } // The request may already have been cancelled.
    }

    static bool Private(byte[] ip) {
        return ip[0] == 10 || (ip[0] == 172 && ip[1] >= 16 && ip[1] <= 31)
                           || (ip[0] == 192 && ip[1] == 168);
    }

    static string Address(HashSet<int> interfaces, bool before) {
        string result = null;
        foreach (var nic in NetworkInterface.GetAllNetworkInterfaces()) {
            if (nic.OperationalStatus != OperationalStatus.Up ||
                nic.NetworkInterfaceType != NetworkInterfaceType.Wireless80211 ||
                !nic.Supports(NetworkInterfaceComponent.IPv4)) continue;
            var info = nic.GetIPProperties();
            var v4 = info.GetIPv4Properties();
            if (!interfaces.Contains(v4.Index) &&
                nic.Description.IndexOf("Wi-Fi Direct", StringComparison.OrdinalIgnoreCase) < 0) continue;
            if (before || result != null) return "busy";
            foreach (var address in info.UnicastAddresses) {
                var ip = address.Address;
                if (ip.AddressFamily != AddressFamily.InterNetwork || !Private(ip.GetAddressBytes())) continue;
                if (address.DuplicateAddressDetectionState != DuplicateAddressDetectionState.Preferred) continue;
                if (result != null) return "busy";
                result = ip.ToString();
            }
        }
        return result;
    }

    public static string Run(int[] indexes) {
        var interfaces = new HashSet<int>(indexes);
        if (Address(interfaces, true) != null) return "busy";
        var ssid = Console.ReadLine();
        var secret = Console.ReadLine();
        if (String.IsNullOrEmpty(ssid) || String.IsNullOrEmpty(secret)) return "cancel";
        ThreadPool.QueueUserWorkItem(_ => {
            try { Console.ReadLine(); } catch { } finally { done.Set(); }
        });
        var pub = new WiFiDirectAdvertisementPublisher();
        pub.Advertisement.IsAutonomousGroupOwnerEnabled = true;
        var access = pub.Advertisement.LegacySettings;
        access.IsEnabled = true;
        access.Ssid = ssid;
        access.Passphrase = new PasswordCredential { Password = secret };
        var listener = new WiFiDirectConnectionListener();
        listener.ConnectionRequested += Join;
        var watch = Stopwatch.StartNew();
        string host = null;
        try {
            if (done.WaitOne(0)) return "cancel";
            pub.Start();
            while (!done.WaitOne(host == null ? 150 : 1000)) {
                var status = pub.Status;
                if (status == WiFiDirectAdvertisementPublisherStatus.Aborted) return "unavailable";
                if (status == WiFiDirectAdvertisementPublisherStatus.Stopped) return "lost";
                if (status == WiFiDirectAdvertisementPublisherStatus.Started) {
                    var current = Address(interfaces, false);
                    if (current == "busy") return "busy";
                    if (host != null && host != current) return "lost";
                    if (host == null && current != null) {
                        host = current;
                        Console.WriteLine("ready " + host);
                        Console.Out.Flush();
                    }
                }
                if (host == null && watch.ElapsedMilliseconds > 16000) return "no-address";
            }
            return "cancel";
        } finally {
            done.Set();
            listener.ConnectionRequested -= Join;
            if (pub.Status == WiFiDirectAdvertisementPublisherStatus.Started) pub.Stop();
        }
    }
}
'@
$cp = New-Object Microsoft.CSharp.CSharpCodeProvider
$p = New-Object System.CodeDom.Compiler.CompilerParameters
$p.GenerateInMemory = $true
$p.ReferencedAssemblies.AddRange([string[]]@(
    "$fx\System.Runtime.WindowsRuntime.dll", "$fx\System.Runtime.dll",
    "$fx\System.Runtime.InteropServices.WindowsRuntime.dll", "$md\Windows.Foundation.winmd",
    "$md\Windows.Networking.winmd", "$md\Windows.Devices.winmd", "$md\Windows.Security.winmd",
    'System.dll', 'System.Core.dll'))
$a = $cp.CompileAssemblyFromSource($p, $src)
if ($a.Errors.HasErrors) { throw 'Missing Windows Wi-Fi components' }
$adapters = [int[]]@(Get-NetAdapter -IncludeHidden | Where-Object {
    $_.Virtual -and $_.InterfaceType -eq 71
} | Select-Object -ExpandProperty InterfaceIndex)
$method = $a.CompiledAssembly.GetType('LocalCaptureNetwork').GetMethod('Run')
[Console]::WriteLine($method.Invoke($null, (, $adapters)))
"""

_ERRORS = {
    "busy": "无线网卡正在用于其他连接。请检查系统移动热点或无线投屏，或使用已有局域网。",
    "unavailable": "无法创建采集网络，请检查无线网卡、移动热点和投屏状态，或使用已有局域网。",
    "no-address": "未取得采集网络地址，请检查无线网卡后重试或使用已有局域网。",
    "lost": "采集网络已断开，请到手机确认录像状态，重新联网后核对原片。",
    "timeout": "创建采集网络超时，请检查无线网卡后重试或使用已有局域网。",
    "system": "无法使用 Windows 本机热点，请检查无线网卡和系统组件，或使用已有局域网。",
}


def _launch():
    if os.name != "nt":
        raise OSError("Windows only")
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    return subprocess.Popen(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", _HELPER],
        creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, encoding="ascii", errors="replace",
    )


def _read(pipe, replies):
    try:
        for line in pipe:
            replies.put(line.strip())
    except (OSError, ValueError):
        pass
    finally:
        replies.put(None)


def _release(proc):
    try:
        proc.stdin.close()  # Signal the private publisher, never stop the OS hotspot.
    except OSError:
        pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)
    finally:
        proc.stdout.close()


class Hotspot:
    """Own one network for the desktop session. Start and stop never block Qt."""
    timeout = 22.0

    def __init__(self):
        self._status = ("idle", None, "")
        self._lock = threading.Lock()
        self._thread = None
        self._cancel = threading.Event()

    @property
    def state(self):
        return self._status[0]

    @property
    def access(self) -> Access | None:
        return self._status[1]

    @property
    def error(self):
        return self._status[2]

    def start(self):
        with self._lock:
            if self.state not in ("idle", "error"):
                return
            self._cancel.clear()
            self._status = ("starting", None, "")
            self._thread = threading.Thread(target=self._run, name="MotionLab local AP", daemon=True)
            self._thread.start()

    def stop(self):
        with self._lock:
            self._cancel.set()
            self._status = ("idle" if self.state in ("idle", "error") else "stopping", None, "")

    def close(self):
        self.stop()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self):
        proc = None
        code = "system"
        try:
            proc = _launch()
            if self._cancel.is_set():
                return
            ssid = "MotionLab-" + secrets.token_hex(3).upper()
            secret = secrets.token_hex(12)
            proc.stdin.write(f"{ssid}\n{secret}\n")
            proc.stdin.flush()
            replies = queue.SimpleQueue()
            threading.Thread(target=_read, args=(proc.stdout, replies), daemon=True).start()
            deadline = time.monotonic() + self.timeout
            while not self._cancel.is_set():
                if self.state == "starting" and time.monotonic() > deadline:
                    code = "timeout"
                    break
                try:
                    line = replies.get(timeout=0.15)
                except queue.Empty:
                    continue
                if not line or not line.startswith("ready "):
                    code = line if line in _ERRORS else ("lost" if self.access else "system")
                    break
                ip = ipaddress.IPv4Address(line[6:])
                if not any(ip in ipaddress.ip_network(n) for n in
                           ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")):
                    code = "no-address"
                    break
                with self._lock:
                    if not self._cancel.is_set():
                        self._status = ("ready", Access(str(ip), ssid, secret), "")
        except (KeyError, OSError, ValueError, subprocess.SubprocessError):
            pass
        finally:
            if proc is not None:
                try:
                    _release(proc)
                except (OSError, subprocess.SubprocessError):
                    code = "system"
            with self._lock:
                self._status = ("idle", None, "") if self._cancel.is_set() else ("error", None, _ERRORS[code])
