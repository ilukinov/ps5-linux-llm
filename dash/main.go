// ps5dash: a text stats screen for the TV console while the PS5 runs the AI server.
// Reads sysfs, /proc and the llama.service journal; draws with ANSI escapes once a second.
package main

import (
	"bufio"
	"fmt"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

const (
	gpuDev = "/sys/class/drm/card0/device"
	width  = 118 // the 16x32 console font gives 120x33 at 1080p
)

// ---------- console setup (Linux VT ioctls) ----------

type consoleFontOp struct {
	op, flags, width, height, charcount uint32
	data                                uintptr
}

func setupConsole() {
	f, err := os.OpenFile("/dev/tty", os.O_RDWR, 0)
	if err != nil {
		return // not on a console (e.g. run over ssh): skip font and blanking
	}
	defer f.Close()
	name := append([]byte("TER16x32"), 0)
	op := consoleFontOp{op: 2 /* KD_FONT_OP_SET_DEFAULT */, data: uintptr(unsafe.Pointer(&name[0]))}
	syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), 0x4B72 /* KDFONTOP */, uintptr(unsafe.Pointer(&op)))
	unblank := byte(4) // TIOCL_UNBLANKSCREEN
	syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), 0x541C /* TIOCLINUX */, uintptr(unsafe.Pointer(&unblank)))
	// never blank, never power down, hide the cursor
	fmt.Print("\033[9;0]\033[14;0]\033[?25l\033[2J")
}

// ---------- readers ----------

func readStr(p string) string {
	b, _ := os.ReadFile(p)
	return strings.TrimSpace(string(b))
}

func readInt(p string) int64 {
	v, _ := strconv.ParseInt(readStr(p), 10, 64)
	return v
}

func hwmon(name string) string {
	ms, _ := filepath.Glob("/sys/class/hwmon/hwmon*")
	for _, m := range ms {
		if readStr(m+"/name") == name {
			return m
		}
	}
	return ""
}

func meminfo() map[string]int64 {
	out := map[string]int64{}
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return out
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	for s.Scan() {
		fs := strings.Fields(s.Text())
		if len(fs) >= 2 {
			v, _ := strconv.ParseInt(fs[1], 10, 64)
			out[strings.TrimSuffix(fs[0], ":")] = v * 1024
		}
	}
	return out
}

func cpuTimes() (idle, total uint64) {
	fs := strings.Fields(strings.SplitN(readStr("/proc/stat"), "\n", 2)[0])
	for i, x := range fs[1:] {
		v, _ := strconv.ParseUint(x, 10, 64)
		total += v
		if i == 3 || i == 4 {
			idle += v
		}
	}
	return
}

// modelName finds the running server's model file from its command line.
func modelName() (engine, model string) {
	ps, _ := filepath.Glob("/proc/[0-9]*/cmdline")
	for _, p := range ps {
		args := strings.Split(readStr(p), "\x00")
		for i, a := range args {
			if (a == "--model" || a == "-m") && i+1 < len(args) {
				engine = "llama.cpp"
				if strings.Contains(strings.Join(args, " "), "citron") {
					engine = "Citron"
				}
				return engine, shardRe.ReplaceAllString(strings.TrimSuffix(filepath.Base(args[i+1]), ".gguf"), "")
			}
		}
	}
	return "", ""
}

func lanIP() string {
	addrs, _ := net.InterfaceAddrs()
	for _, a := range addrs {
		if n, ok := a.(*net.IPNet); ok && !n.IP.IsLoopback() && n.IP.To4() != nil {
			return n.IP.String()
		}
	}
	return "-"
}

// ---------- request log from the journal ----------

type request struct {
	at                    time.Time
	promptN, cached, genN int
	prefillTPS, decodeTPS float64
}

var (
	citronRe  = regexp.MustCompile(`prefill (\d+) tokens \(([\d.]+) tok/s\), (\d+) cached; decode (\d+) tokens \(([\d.]+) tok/s\)`)
	lPromptRe = regexp.MustCompile(`prompt eval time = .*/\s*(\d+) tokens .*?([\d.]+) tokens per second`)
	lEvalRe   = regexp.MustCompile(`(?:^|\|)\s*eval time = .*/\s*(\d+) tokens .*?([\d.]+) tokens per second`)
	shardRe   = regexp.MustCompile(`-\d{5}-of-\d{5}$`)
	mu        sync.Mutex
	reqs      []request
	tokensOut int
)

func addReq(r request) {
	mu.Lock()
	defer mu.Unlock()
	reqs = append(reqs, r)
	if len(reqs) > 200 {
		reqs = reqs[len(reqs)-200:]
	}
	tokensOut += r.genN
}

func atoi(s string) int     { v, _ := strconv.Atoi(s); return v }
func atof(s string) float64 { v, _ := strconv.ParseFloat(s, 64); return v }

func followJournal() {
	for {
		cmd := exec.Command("journalctl", "-u", "llama.service", "-f", "-n", "300", "-o", "short-unix", "--no-pager")
		out, err := cmd.StdoutPipe()
		if err == nil && cmd.Start() == nil {
			s := bufio.NewScanner(out)
			var pending request // llama.cpp prints prompt and eval on separate lines
			for s.Scan() {
				line := s.Text()
				at := time.Now()
				if sp := strings.IndexByte(line, ' '); sp > 0 {
					if t, err := strconv.ParseFloat(line[:sp], 64); err == nil {
						at = time.Unix(int64(t), 0)
					}
				}
				if m := citronRe.FindStringSubmatch(line); m != nil {
					addReq(request{at, atoi(m[1]), atoi(m[3]), atoi(m[4]), atof(m[2]), atof(m[5])})
				} else if m := lPromptRe.FindStringSubmatch(line); m != nil {
					pending = request{at: at, promptN: atoi(m[1]), prefillTPS: atof(m[2])}
				} else if m := lEvalRe.FindStringSubmatch(line); m != nil {
					pending.at, pending.genN, pending.decodeTPS = at, atoi(m[1]), atof(m[2])
					addReq(pending)
					pending = request{}
				}
			}
			cmd.Wait()
		}
		time.Sleep(5 * time.Second)
	}
}

// ---------- drawing ----------

const (
	reset = "\033[0m"
	dim   = "\033[2m\033[37m"
	bold  = "\033[1m\033[97m"
	blue  = "\033[94m"
	cyan  = "\033[96m"
	green = "\033[92m"
	yel   = "\033[93m"
	red   = "\033[91m"
)

func bar(frac float64, n int) string {
	if frac < 0 {
		frac = 0
	}
	if frac > 1 {
		frac = 1
	}
	k := int(frac*float64(n) + 0.5)
	c := green
	if frac > 0.9 {
		c = red
	} else if frac > 0.75 {
		c = yel
	}
	// lower half blocks: the empty top half of each row keeps stacked bars apart
	return c + strings.Repeat("▄", k) + "\033[90m" + strings.Repeat("▄", n-k) + reset
}

func tempColor(c float64) string {
	switch {
	case c >= 85:
		return red
	case c >= 70:
		return yel
	}
	return green
}

func gib(b int64) string { return fmt.Sprintf("%.1f", float64(b)/(1<<30)) }

func ago(t time.Time) string {
	d := time.Since(t)
	switch {
	case d < time.Minute:
		return fmt.Sprintf("%ds ago", int(d.Seconds()))
	case d < time.Hour:
		return fmt.Sprintf("%dm ago", int(d.Minutes()))
	}
	return fmt.Sprintf("%dh ago", int(d.Hours()))
}

// big digits, 3 columns x 5 rows each, for the headline tok/s
var glyph = map[rune][5]string{
	'0': {"███", "█ █", "█ █", "█ █", "███"}, '1': {" █ ", "██ ", " █ ", " █ ", "███"},
	'2': {"███", "  █", "███", "█  ", "███"}, '3': {"███", "  █", "███", "  █", "███"},
	'4': {"█ █", "█ █", "███", "  █", "  █"}, '5': {"███", "█  ", "███", "  █", "███"},
	'6': {"███", "█  ", "███", "█ █", "███"}, '7': {"███", "  █", "  █", "  █", "  █"},
	'8': {"███", "█ █", "███", "█ █", "███"}, '9': {"███", "█ █", "███", "  █", "███"},
	'.': {"   ", "   ", "   ", "   ", " █ "}, '-': {"   ", "   ", "███", "   ", "   "},
}

func bigText(s string) [5]string {
	var rows [5]string
	for _, r := range s {
		g, ok := glyph[r]
		if !ok {
			continue
		}
		for i := range rows {
			for _, c := range g[i] {
				rows[i] += string(c) + string(c)
			}
			rows[i] += "  "
		}
	}
	return rows
}

// chart draws the last decode speeds as columns, h rows tall.
func chart(vals []float64, h int, max float64) []string {
	rows := make([]string, h)
	for r := 0; r < h; r++ {
		var b strings.Builder
		level := max * float64(h-r) / float64(h)
		for _, v := range vals {
			if v >= level-max/float64(2*h) {
				b.WriteString(cyan + "██" + reset + " ")
			} else {
				b.WriteString(dim + "  " + reset + " ")
			}
		}
		rows[r] = fmt.Sprintf("%s%4.0f%s │ %s", dim, level, reset, b.String())
	}
	return rows
}

func main() {
	setupConsole()
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGTERM, syscall.SIGINT)
	go func() { <-sig; fmt.Print("\033[0m\033[2J\033[H\033[?25h"); os.Exit(0) }()
	go followJournal()

	gpu, cpuMon, ps5 := hwmon("amdgpu"), hwmon("k10temp"), hwmon("ps5_fan")
	var busy [8]int64 // gpu_busy_percent sampled every 125 ms
	bi := 0
	go func() {
		for {
			busy[bi%len(busy)] = readInt(gpuDev + "/gpu_busy_percent")
			bi++
			time.Sleep(125 * time.Millisecond)
		}
	}()
	idle0, total0 := cpuTimes()
	engine, model := modelName()
	ip := lanIP()

	for tick := 0; ; tick++ {
		time.Sleep(time.Second)
		if tick%10 == 0 {
			engine, model = modelName()
			ip = lanIP()
		}
		idle1, total1 := cpuTimes()
		cpu := 0.0
		if total1 > total0 {
			cpu = 1 - float64(idle1-idle0)/float64(total1-total0)
		}
		idle0, total0 = idle1, total1
		var gb int64
		for _, v := range busy {
			gb += v
		}
		gbusy := float64(gb) / float64(len(busy)) / 100
		gtt, gttTot := readInt(gpuDev+"/mem_info_gtt_used"), readInt(gpuDev+"/mem_info_gtt_total")
		sclk := readInt(gpu+"/freq1_input") / 1e6
		gT := float64(readInt(gpu+"/temp1_input")) / 1000
		cT := float64(readInt(cpuMon+"/temp1_input")) / 1000
		sT := float64(readInt(ps5+"/temp1_input")) / 1000
		fan := float64(readInt(ps5+"/pwm1")) / 255
		mi := meminfo()
		memTot, memAvail := mi["MemTotal"], mi["MemAvailable"]
		swapUsed := mi["SwapTotal"] - mi["SwapFree"]
		up := atof(strings.Fields(readStr("/proc/uptime") + " 0")[0])
		load := strings.Join(strings.Fields(readStr("/proc/loadavg") + " - - -")[:3], "  ")

		mu.Lock()
		rs := append([]request(nil), reqs...)
		total := tokensOut
		mu.Unlock()

		var o strings.Builder
		line := func(f string, a ...any) { o.WriteString(fmt.Sprintf(f, a...) + "\033[K\n") }
		o.WriteString("\033[H")
		line("")
		status := dim + "idle" + reset
		if gbusy > 0.3 {
			status = green + "● working" + reset
		}
		if model == "" {
			status = red + "● server not running" + reset
		}
		line("  %sPS5%s  %sAI MODE%s   %s   %s%s%s", bold, reset, blue, reset, status,
			dim, strings.Repeat(" ", 52)+time.Now().Format("Mon 15:04:05"), reset)
		line("  %s%s%s  %s%s%s", cyan, engine, reset, bold, model, reset)
		line("  %s%s%s", dim, strings.Repeat("─", width), reset)

		// headline: last request
		head := "--"
		var last request
		for i := len(rs) - 1; i >= 0; i-- { // newest reply long enough to time; else the newest
			if last = rs[i]; rs[i].genN >= 16 {
				break
			}
		}
		if len(rs) > 0 {
			head = fmt.Sprintf("%.1f", last.decodeTPS)
		}
		big := bigText(head)
		info := []string{
			dim + "LAST REQUEST" + reset,
			"",
			fmt.Sprintf("decode   %s%d%s tokens", bold, last.genN, reset),
			fmt.Sprintf("prefill  %s%d%s tokens  %s%.0f tok/s%s  (%d cached)", bold, last.promptN, reset, cyan, last.prefillTPS, reset, last.cached),
			"",
		}
		if len(rs) > 0 {
			info[4] = dim + ago(last.at) + fmt.Sprintf("   %d requests, %d tokens since start", len(rs), total) + reset
		}
		for i := 0; i < 5; i++ {
			unit := "      "
			if i == 4 {
				unit = "tok/s "
			}
			line("  %s%s%s%s %s%s  %s", green, big[i], strings.Repeat(" ", max(0, 40-len([]rune(big[i])))), reset, dim, unit, reset+info[i])
		}
		line("")

		// decode history
		n := 36
		var vals []float64
		mx := 120.0
		for _, r := range rs {
			if r.genN >= 16 { // tiny replies (warm-ups, titles) say little about speed
				vals = append(vals, r.decodeTPS)
			}
		}
		if len(vals) > n {
			vals = vals[len(vals)-n:]
		}
		for _, v := range vals {
			if v > mx {
				mx = (float64(int(v)/40) + 1) * 40
			}
		}
		line("  %sDECODE SPEED, last %d replies (tok/s)%s", dim, n, reset)
		for _, r := range chart(vals, 6, mx) {
			line("  %s", r)
		}
		line("  %s%s%s", dim, strings.Repeat("─", width), reset)

		// hardware
		line("  %-10s %s %3.0f%%   %s%5d MHz%s", "GPU", bar(gbusy, 40), gbusy*100, cyan, sclk, reset)
		line("  %-10s %s %s / %s GiB", "GPU MEM", bar(float64(gtt)/float64(max(gttTot, 1)), 40), gib(gtt), gib(gttTot))
		line("  %-10s %s %s / %s GiB   %savailable %s GiB   swap %s GiB%s", "RAM",
			bar(1-float64(memAvail)/float64(max(memTot, 1)), 40), gib(memTot-memAvail), gib(memTot), dim, gib(memAvail), gib(swapUsed), reset)
		line("  %-10s %s %3.0f%%   %sload %s%s", "CPU", bar(cpu, 40), cpu*100, dim, load, reset)
		line("  %-10s %s %3.0f%%", "FAN", bar(fan, 40), fan*100)
		line("")
		line("  %-10s SoC %s%3.0f°C%s    GPU %s%3.0f°C%s    CPU %s%3.0f°C%s", "TEMP",
			tempColor(sT), sT, reset, tempColor(gT), gT, reset, tempColor(cT), cT, reset)
		line("")
		line("  %s%s   http://%s:8081/v1   up %dh %02dm%s", dim, "ps5.local", ip, int(up)/3600, int(up)%3600/60, reset)
		o.WriteString("\033[J")
		os.Stdout.WriteString(o.String())
	}
}
