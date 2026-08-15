# 2026-08-14 Mingfan Real-YOLO 与全长样例验证

## 结论与证据边界

第一次 `full` 确实暴露了分段根因：全长样例被切成一个贯穿
`555.45125s` 的回合，包含 `1,734` 个伪 hit，选择为空，render stage
exit `2`。该失败保留在本文后半部，没有被修复后结果覆盖。

Task 6 随后记录了分段修复、第二次 full 和真实浏览器工作流；保留的 full
产物显示 4 个数据驱动的有界回合、选中 `91.95s` 回合和可 probe 的成片。
但本地 `results/mingfan-real-yolo/short/` 仍是更早的 job/revision，未保留 Task 6
所称“新鲜 short”的 per-run stage、analysis 和 report。更重要的是，旧 short
恰好为一个覆盖 `[0.0, 60.033]` 的回合、200 hits、0 selection，且没有绑定的
人工连续对打说明；Task 7 的 gate v3 会拒绝它。因此，下表把历史远端观察与
当前可授权状态分开；本轮不补造 short evidence，合并或再次 full 前必须在新代码上
完成并回读一次 post-fix remote short。

| Gate | 状态 | 实际证据 |
| --- | --- | --- |
| Code | passed | Task 7 修复后 Ruff exit `0`；完整 Python `520 passed`；Mingfan 脚本子集 `96 passed`；Web `88 passed`；TypeScript/Vite build、Bash 语法和 diff check 均 exit `0` |
| Real-YOLO | post_fix_remote_short_required | Task 5 的旧 v2 gate 有 YOLO provenance，但质量形状应失败；Task 6 所称新 short 缺少对应本地 readback，不能作为 v3 授权证据 |
| Sample | historical_remote_observation | 保留 full 产物为 4 个有界回合、2,150 tracks / 31,327 observations、选中 `91.95s`；不替代新的 short prerequisite |
| Render / Probe | historical_remote_observation | 保留成片为 `91.966667s`，probe 记录 H.264 1280×720 yuv420p 与 AAC 单声道 48 kHz |
| Browser | historical_pass_with_one_not_run | Task 6 记录真实长片 UI 主流程、播放和下载通过；“重新检查状态”为 `not_run`；本轮未重跑浏览器 |
| Cloud | not_run | 仅使用隔离远程计算目录，不是服务部署 |
| Accuracy | not_evaluated | 无人工完整回合真值；report 明确记录 `human rally truth was not provided` |

## Task 7 最终审查修复波

最终静态审查确认 2 项 Important：旧 gate v2 会让“单回合覆盖整个 short
窗口”的已知失败形状通过；发布回滚在删除或恢复失败时可能中断并清掉尚未恢复的 backup。
本轮先用失败回归复现，再完成一个统一修复波：

- gate 升级为 version 3，从 analysis、rallies、selection、report 和对应 artifact
  重新计算并绑定窗口、回合、hit、coverage 与 selection 事实；单个回合覆盖整个窗口时默认失败；
- 人工例外只能来自脚本外部自行编写的 `short-human-review.json`，并完整绑定 job、两段
  source identity、窗口、project、model、contract、config、weights 和所有 artifact digest；
  gate 只公开是否使用、决定和 artifact SHA-256，full 前会重读内容和 digest；
- rollback 按逆序尝试所有新条目删除与旧条目恢复，任一恢复不完整时保留 backup/staging，
  通过专用退出码阻止外层 EXIT trap 再次删除 recovery staging，并只返回固定 JSON 与
  32 位 recovery token；原始 SSH/路径诊断不进入 wrapper 输出；
- 6 项 Minor 同波处理：setup 的预测与 digest 共用 descriptor-backed model snapshot，
  setup/validation SSH 失败输出固定脱敏 JSON，补齐 continuity `0.49/0.5`、hash 期间变更、
  路径替换测试，收窄 privacy 表述，并把旧 short readback 明确降级为历史证据。

本轮修复只完成本地代码与行为门；没有同步该修复、没有运行 post-fix remote short/full，
也没有重跑真实浏览器。2026-08-15 的只读远端边界复核显示：三个受控根无 owner/symlink
违规，runner lock free，重型任务为 0，验证端口 `8000/15174` 监听为 0，incoming/backup
条目为 0，受控 result/report/stage JSON 的绝对路径/用户名命中为 0。该复核没有写远端状态，
也不构成新的 Real-YOLO 或 Sample 证据；Code gate 的通过不会提升下表其余历史或待执行门。

## 本地兼容性修复与代码门

执行前 worktree 在 `896d250` 为 clean，两段用户批准媒体均为可读普通非符号链接文件。
首次真实同步暴露了三项系统 openrsync 兼容问题；每一项都先完成最小复现和失败回归，
再做单一修复、完整复核和提交，没有放宽远端隔离或 gate 条件。

| 阶段 | 退出码 / 耗时 | 根因与处置 |
| --- | --- | --- |
| project staging 首次 | `1` / `5.17s` | openrsync 不支持 `--protect-args`；回归先 RED，修复提交 `5cbf488` |
| project staging 第二次 | `255` / `4.60s` | bracketed IPv6 目标被 openrsync 拆成无效 ssh argv；保留同一目标地址，改用 ssh `HostName` 覆盖；提交 `3167b1d` |
| source staging 第三次 | `1` / `8.71s` | openrsync 拒绝 `--chmod=F600`；改用等价符号权限 `Fu=rw,Fgo=`；提交 `0a9b898` |
| 最终同步 | `0` / `37.34s` | 输出确认发布 1 份 allow-listed project payload 和恰好 2 个媒体文件 |

修复后的新鲜门：

- `65 passed in 83.08s`（Task-4 脚本测试）；
- `486 passed in 105.48s`（完整 Python suite）；
- Ruff、`bash -n`、`git diff --check` 均 exit `0`；
- 最终 project revision 为
  `sha256:99a1273921bdef16f60699b0eed1ab9717f0f7e48dee3faff7b25d5b0e300f14`。

## Sync 与 setup

最终同步 wrapper exit `0`，耗时 `37.34s`。发布后远端 project revision 与本地完全一致，
两段媒体的大小与本地 SHA-256 逐字节一致，两个临时 staging 根均为空。

首次 setup 的本地 SSH wrapper 在 `2893.84s` 后因远端关闭连接而 exit `255`，没有输出
setup JSON。只读检查证明远端 setup bash 和受限 `uv sync` 子进程仍持有 runner lock
并继续增长受控 model root；没有重跑或终止它。该进程最终自行完成并释放 lock。
随后独立只读状态回读与一次空白帧 CPU 预测 exit `0`，最后一次幂等、未修改脚本的
setup wrapper 复跑也 exit `0`，耗时 `5.72s`，最终 JSON 与独立摘要一致：

| 字段 | 实际值 |
| --- | --- |
| Python | `3.12.13` |
| Ultralytics | `8.4.118` |
| Torch | `2.13.0+cu130` |
| inference device | `cpu` |
| model | `yolo11n.pt`，普通非符号链接文件，mode `0600`，`5,613,764` bytes |
| model SHA-256 | `sha256:0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| blank-frame prediction | `passed`，64×64，CPU |

没有安装 sudo/system package、驱动或 ROCm，也没有启动常驻服务。

## 历史 Short gate v2 的持久化证据

| 字段 | 实际值 |
| --- | --- |
| wrapper | exit `0`，`82.34s` |
| stage analyze | `started` 到 `passed` 为 80 秒 |
| job ID | `1b1ec4bfe1a84e70ba2e2d10cc581355` |
| run ID | `a7ad56eefc305eca2540213a` |
| gate schema | `mingfan-real-yolo-short-gate` version 2（已被 Task 7 version 3 取代） |
| gate | 历史记录为 `status=passed`；按 v3 质量条件应失败，不能授权新的 full |
| source | 60.033 秒，960×544，约 30 fps，H.264；AAC 单声道 48 kHz |
| model identity | analysis、report、gate 和 setup 均为同一 SHA-256；provider `ultralytics`，device `cpu` |
| tracks | 255，全部 `source=yolo_person` |
| observations | 3,563，全部 `source=yolo_person` |
| temporal observation coverage | 600 个唯一采样时刻，覆盖 0.1s 到 60.0s |
| per-track coverage | min `0.0016667`，max `0.4883333`，mean `0.0232876` |
| hits / rallies | 200 / 1；唯一回合 `[0.0, 60.033]` |
| selection | 0 个回合，0 秒 |
| fallback | gate `fallback_warning=false`；analysis/report warnings 中无 `motion-component` fallback |

analysis 和 report 的实际 SHA-256 分别为：

- `sha256:40c0245dfb769ec18abdeac76364fd8e6df7794155a31c6caadcc519d2ee4bdf`；
- `sha256:19d6a17b1d377d6e69a7c6e9249702af74426bc60886a2994b1fca944f9f0a59`。

两者与 gate 中的 artifact digest 完全一致。warnings 只有：

- participant association 在 merge/split 时存在歧义，未分配不确定 observation；
- pose model unavailable；
- shuttle model unavailable。

这些 warning 不构成 motion fallback，但说明当前短片上的参与者关联和动作/球特征仍不完整。
唯一回合覆盖整个窗口且 selection 为空；没有单独的人审 artifact 说明素材确为连续对打。
因此该 v2 pass 只保留为历史 provenance 记录，不再是有效质量门。

## 第一次 Full：分析通过，Sample 与 render 失败

执行命令为 `bash scripts/mingfan/validate_remote.sh full`。远端 run
`5cc68fadb9411f79a63b4ea8` 的持久化 stage 证据如下：

| stage | UTC 时间 | 结果 |
| --- | --- | --- |
| short gate / input check | `18:38:07` | exit 0 |
| analyze | `18:38:07`—`18:49:01` | exit 0，654s |
| render | `18:49:01`—`18:49:02` | exit 2 |

远端完成后，本地 ProxyJump/SSH 仍无输出地挂起；确认远端无进程且 lock free 后，
仅终止本地残留链。本地 wrapper 的自然 exit 和 stdout/stderr 因而为 `not_observed`；
终止残留 transport 后本地会话 exit `255`，不能把它冒充远端 validator 的退出码。

full job `c112446492664295be812174e4480489` 的结构化证据：

- `cache_hits=0`，不是旧缓存结果；source、project、model、config、weights 与当时
  通过的 short gate 完全绑定；独立 `verify-gate` exit `0`；
- 模型仍为 Ultralytics `yolo11n.pt` / CPU，摘要
  `sha256:0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`；
- `2,150` 个 track、`31,327` 个 observation 全部为 `yolo_person`；
  `5,550` 个唯一采样时刻覆盖 `0.1s`—`555.3s`；
- coverage min `0.0001800`、max `0.0959496`、mean `0.0026230`；
- warnings 仍只有 participant association 歧义、pose unavailable、shuttle unavailable，
  没有 motion-component fallback；
- 仅 1 个回合 `[0.0, 555.45125]`，包含 `1,734` hits；最大 hit gap 恰为
  `2.0s`，没有任何 gap 大于配置的 `max_hit_gap_s=2.0`；
- selection 和 EDL 为空，report 为 `review_ready` / `final=false`，verification 中
  clips 为空、final highlight 为 null；数据库没有 render generation 或新增 artifact。

render 的确定性阻断原因是 `analysis selection contains no rallies`：CLI 在空 selection
处直接返回 `2`，尚未进入 FFmpeg/render/probe。wrapper 将原始 stderr 写入临时文件并在
cleanup 删除，因此该文本是由持久化空 selection、stage exit 2 和对应确定性代码分支共同
确认，不声称保存了原始 stderr 文件。

## 根因、TDD 修复与修复后远端阻断

Phase 2 对比发现：已有 rally tests 能在 hit gap `>2.0s` 或显式 `pickup/relaxed`
时正确分段，但生产 pipeline 只把 fused hits 交给 rally machine；生产 extractor 从不产生
`pickup/relaxed`。全长缓存有 `4,013` 个 motion peak 和 `1,476` 个 audio transient。
YOLO track 的 observation-count p25/median/p75 分别只有 `1/4/15`；每个短碎片使用自身
局部阈值产生 action peak，这些峰填满真实的低稳定活动间隔。音频本身在候选间隔仍有噪声，
不能单独作为分隔证据。

单一假设是：未验证 actor 稳定性的 `yolo_person` motion action 持续制造伪 hit，跨过
真实 rest。最小修复要求 YOLO actor 的 observation span 至少覆盖既有
`max_hit_gap_s`，且 continuity 至少 `0.5`；legacy motion-component、pose、shuttle 和
音频置信度增强不变。音频不能把不稳定 visual actor 重新变成 hit。

TDD 证据：

- RED：`test_fragmented_yolo_tracks_cannot_bridge_stable_rally_gap` exit `1`；期望两个
  稳定 hit group，实际被 8 个单 observation 伪 actor 串成 1 个回合；
- GREEN：同一测试 exit `0`，`1 passed in 1.09s`；
- focused rally/signals/pipeline：`190 passed in 8.18s`；
- 完整 Python：`487 passed in 84.64s`；Web `88 passed`，build exit `0`；
  Ruff、Bash syntax、diff check exit `0`。

对原 full cache 的只读精确仿真会保留 469 个稳定 YOLO track、2,632 个 motion peak，
形成 4 个数据驱动的 hit group；对 short cache 保留 50 个稳定 track、307 个 peak 和
164 个 hit，仍是一个 short group。此仿真只用于解释修复，不替代重新 short/full 实跑。

修复后 project revision 改变，旧 short gate 必须失效。三次 unchanged sync wrapper
分别在 reference/source/source 媒体 staging 时 exit `255`；原始诊断复现
`Connection ... closed by remote host` 和 rsync `unexpected end of file`。每次都在 publish
前失败并完成精确 staging cleanup；远端 project/media 保持旧摘要、lock free，无残留进程。
5 次小型 SSH 与 3 次 rsync dry-run 均通过，说明传输失败是间歇性的大文件 transport
阻断；没有投机修改 keepalive、带宽、驱动或 firewall，也没有绕过 sync/short gate。

### Transport Phase 2：受控同一媒体复用（仅本地代码门）

只读核验已确认远端已发布的两段媒体与本地批准输入在普通文件、size 和 SHA-256 上完全
一致，因此评估了不重复传输大媒体、只发布新 project revision 的受控路径。事务仍先创建
唯一 `.incoming` containment 并 staging allow-listed project；随后用 staging 中的新 identity
tool 获取 runner lock，对 live `input/source.mp4` 和 `input/reference.mp4` 同时核验普通文件、
owner、containment、size 和 SHA-256。该第一次核验只决定是否需要传输，不能授权发布。

最终 publish 必须再次获取同一把 lock，并在任何 live project/media mutation 前重检两段
身份：两段都匹配时保持媒体 inode 不变，只发布 project；普通 missing/content mismatch 时
仍必须 staging exactly two media，且两段 staged identity 都匹配才能发布；symlink、special、
owner/containment 错误或 hashing 期间身份变化均 fail closed。若第一次核验后发生并发替换，
最终重检会因没有 staged media 而拒绝，旧 live project 不变。媒体替换分支的第二段 publish
被注入失败时，测试确认新 project 和第一段新媒体均删除，旧 project 与两段旧媒体逆序恢复。

TDD 和新鲜门禁如下：

- RED：4 个行为测试 exit `1`，分别观察到 identical media 仍执行 3 次 rsync、mismatch
  缺少预检 lock、预检后并发替换错误 exit `0`、unsafe live symlink 在拒绝前已传两段媒体；
- GREEN：相同行为选择 `4 passed`；完整 Mingfan script suite `69 passed in 58.74s`；
- 完整 Ruff 和 Python：exit `0`，`491 passed in 91.47s`；
- Web：`88 passed`，TypeScript/Vite build exit `0`；
- Bash syntax 和 `git diff --check`：exit `0`。

上述发布路径随后完成真实同步。精确 sync wrapper exit `0`，耗时约 `7.06s`，
仅发布 project，两段已发布媒体的 size/SHA-256 在锁内与批准输入一致，
incoming/backups 为空。新 project revision 为
`sha256:f92e4a676234a3a2fce318767a6242eecbc31b1a2f40da0aa414833b11d8b83a`。
因同步前没有记录历史 inode，只声称本次一致媒体路径未发布新媒体，
不声称同步前后 inode 相等。

## Task 6 所称新 Short 与修复后 Full

Task 6 文本记录 short wrapper 和 persisted verifier 均 exit `0`：job
`cf843610c7254386b6104f134c0a2abd`，run `b847a4b6bdef8bf30dcedfec`，
255 tracks、3,563 observations 全部为 `yolo_person`，并称其与上述 project revision
绑定。但本地 short readback 仍是旧 job `1b1ec4bfe1a84e70ba2e2d10cc581355`
和旧 revision `sha256:99a127...`；新的 per-run stage、analysis 和 report 不在留存集中。
所以下述 full 结果是保留的历史远端执行证据，Task 6 的新 short 声明不能在本地独立回读，
也不满足新增 v3 质量门。必须执行 post-fix remote short 后才能再次授权 full。

第二次 full 的远端持久化 stage 证据为：

| 字段 | 实测值 |
| --- | --- |
| run / job | `1e464f43c3be189312971511` / `eedd44b2fa634995b2d7b94675288477` |
| generation | `2465c8576298b5331d459063e3b960ec22fa5a24f22e4292` |
| analyze | `19:45:19Z`—`19:56:23Z`，passed |
| render | `19:56:23Z`—`19:57:01Z`，passed |
| cache | `cache_hits=0`，不是旧结果 |
| YOLO 证据 | 2,150 tracks / 31,327 observations，全部为 YOLO |

四个分段为：

- `0.65–124.10`，341 hits；
- `124.75–275.30`，406 hits；
- `275.45–367.40`，225 hits；
- `368.65–555.45125`，494 hits。

分析选中 `rally-0003`，时长 `91.95s`。render report 为 `final/succeeded`，
成片媒体校验通过：`91.966667s`，H.264，1280×720，yuv420p，AAC 单声道
48 kHz；成片 SHA-256 为
`ff282dfac13d220f27f913d7fec0993841eb7ecbc6d9f6f7fb35be8e19a49c75`。

远端完成后本地持久 PTY 仍卡住。只读确认无重型进程且 lock free 后，
仅中断本地残留 PTY，本地会话因而 exit `255`。wrapper 的自然 exit/stdout 仍是
`not_observed`；这不否定上述远端 persisted stage 和产物证据，也不把 `255`
冒充为 validator 的自然退出码。

## Browser checklist

服务只绑定远端 loopback `8000/15174`，通过本地 loopback `18080/15173`
转发。首次非交互启动因 `uv` 不在 PATH 中 exit `127`；仅补充已批准的用户级
PATH 后重启，没有改 SSH route、bwlimit、keepalive 或新增 public listener。

真实浏览器 job 为 `ae0305a6c402403a8e1364183afe353f`：

| 项目 | 结果 | 可见证据 |
| --- | --- | --- |
| source / reference upload | passed | 真实 file chooser 完成两段上传 |
| ROI / confirmation | passed | ROI `960×544`，确认后创建任务 |
| model badge | passed | `真实 YOLO · yolo11n.pt · CPU` |
| analysis / refresh | passed | 同一 job 从 20% 到待复核 70%；分析中刷新和浏览器重连后均恢复同一任务 |
| bounded rallies | passed | 4 个候选，边界与 full persisted result 一致 |
| target-player / letterbox | passed | 黑边点击显示“黑边区域不能用于目标选择”；画面内选中约 `19.9% / 49.8%` |
| review-required recovery | passed | 目标模式缓存复分析明确提示个人高光证据歧义；切回全场后缓存恢复 4 个候选 |
| weight reanalysis | passed | “暴力杀球”权重 `0.10/0.50/0.10/0.15/0.10/0.05`，缓存复分析回到 70% |
| boundary review | passed | `rally-0003` 起点 `275.45`→`275.50`，保存、刷新后仍为 `275.5` |
| render | passed | 可见状态从渲染中 80% 到已完成 100% |
| playback | passed | 成片 `duration=91.9`、`readyState=4`；实际播放时 `currentTime=1.60773`、`paused=false` |
| downloads | passed | 分析报告、高光成片、单回合三个 download event 都触发并落盘 |
| “重新检查状态” | not_run | 本次请求均得到可确认响应，没有 unresolved intent，因而该控件从未出现；没有绕过 UI 伪造该证据 |

浏览器页面最后已关闭。本地 `18080/15173` 和远端 `8000/15174` 均已确认
无监听，runner lock free；无关的 public `5173` 仍为原 PID `3249`。

## 资源与留存

short 完成后的远端 load average 为 `24.84 / 20.74 / 19.73`。文件系统使用率
为 `82%`，可用 `345,381,708 KiB`。受控 project、data、model 三个根分别占用
`5,578,500 KiB`、`50,488 KiB`、`5,582,824 KiB`；runner lock 无持有者。

本轮复核时，Git 忽略目录 `results/mingfan-real-yolo/short/` 实际只保留：

- 旧 job/revision 的 `short-gate.json`；
- 旧 run 的 latest 和 per-run stage JSONL。

Task 6 新 short 的 analysis/report/per-run stage 并未保留；不能从旧文件反推或重建。
本轮检查的 public result/report JSON 与上述 copied evidence JSON/JSONL 不包含远端绝对路径、
用户名、私有媒体文件名或凭据。该声明不覆盖 runner 脚本和实施计划：它们按设计包含运维账号、
受控远端根和已批准本地输入路径。

full 的忽略 evidence 目录保存历史失败与修复后成功的 latest/per-run stage JSONL，
以及 result、report、rallies、selection、EDL、features、render report、最终成片和
independent probe。远端与本地的 stage、result、render report 和成片 SHA-256 已逐项一致。
没有复制数据库、signal cache、原始私有媒体、依赖、绝对路径或其他项目数据。
