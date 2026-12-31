# Beat Paradise 開発引き継ぎ

**作業開始点は [codex/album-52871245815](https://github.com/physics11688/Beat-Paradise/tree/codex/album-52871245815)。** 引き継ぎ前の基準コミットは `8ecef8d`。公開用 main は確認時点で v0.73（`ceed296`）。高速化は開発ブランチに反映済み。main へのマージ・公開はしていない。

## docs/index.html の作り方（v0.74以降）

docs/ は `research/acemusic/assemble_preview.py` が毎回作り直す。docs/index.html を直接書き換えても次のリリースで消える。
高速化などのゲーム本体の変更は、`research/acemusic/album_perf.patch` のような「ビルド後のページに当てるパッチ」か、
assemble_preview.py の置換関数として入れる。v0.74 は本ブランチの docs/index.html の変更（ジャズ2曲の stages 部分を除く）を
album_perf.patch として取り込んだ。ジャズ・ビッグバンド・オーケストラの6曲は別ジャンルの新曲に差し替え済み。

## 次に解きたい問題

初回起動でも、実伴奏・演出・採点精度を維持して、曲中のフレーム間隔が25msを超える回数をゼロに近づけたい。再起動後の成績も維持する。ユーザーはトークン消費を強く気にしている。**巨大な docs/index.html は全文表示しない。** 譜面配列が長い1行に入っている。変更時も巨大な差分を会話に出さない。例として以下は該当関数の短い断片だけを表示する。

```sh
git branch --show-current
git diff --stat 8ecef8d HEAD -- docs/index.html
rg -n -o '.{0,36}function (frame|hit|audioAt|updateBarWindow|loadRecordedBacking)\(.{0,140}' docs/index.html
```

## 採用済みの処理

- `restartPop`、`hitRing`、`perfectFeedback` でアニメーションを再利用し、HUDの同値更新を抑制。MISSの×は生成時に非表示で用意。
- `updateBarWindow` で表示中と前後1小節の音符を保持。通過した小節と判定対象の参照を外す。画面幅変更・再挑戦時も確認する。[部分描画の比較](https://github.com/physics11688/Beat-Paradise/actions/runs/52764892462)はCPU8倍制限・2曲で25ms超が850回から38回。全曲通常速度の数値とは分ける。
- `loadRecordedBacking` の振幅検査は16,384サンプルの配列を再利用して全チャンネルの全サンプルを検査する。音源自体は変更していない。[実伴奏比較](https://github.com/physics11688/Beat-Paradise/actions/runs/52871245815)。
- `frame` は50ms以上の停止検出後に40msだけMISS確定と終了判定を保留。`hit` は復帰時に限り、停止中の打刻時刻を320ms未満まで扱う。採点窓を広げていない。常時250ms保留する案は通常のMISS表示が遅れるため見送り。
- Velvet Beat と Pocket Shuffle は伴奏 manifest に合わせて swing=0.5 を明記。ジャンル推定に戻すと起動前に一致検査で止まる。メトロノームはユーザー指定の4分音符のみ。試験中はオフ。
- 以前のローカル試遊用 Beat-Paradise-Test.html は伴奏なしの別物。実伴奏の基準に使わない。

## 全100曲の基準値

[初回・再起動後の200回](https://github.com/physics11688/Beat-Paradise/actions/runs/52882610535) は `dbdb46b` の `.github/workflows/paired.yml` と `tests/perf-clean.cjs` を参照。曲ごとに独立したGitHub ActionsのLinux環境を用意。同じ環境でChromeを終了し、再起動して同曲を再測定。初回にChrome本体の先読みなし。CPU制限なし、モバイル幅、HARD、自動打鍵、全曲完走。各曲の12%、45%、80%地点で伴奏信号も採取。

| 条件 | 25ms超ゼロの曲 | 25ms超 | 50ms以上 | 最長 | 満点の音符 |
|---|---:|---:|---:|---:|---:|
| 初回 | 34/100 | 76 | 22 | 196.1ms | 16,473/16,473 |
| Chrome再起動後 | 100/100 | 0 | 0 | 24.4ms | 16,473/16,473 |
| Worker試験・初回 | 40/100 | 72 | 25 | 207.3ms | 16,473/16,473 |

[曲別ペア集計](tests/results/Beat-Paradise-100-paired.csv) と [Worker比較](tests/results/Worker-100.csv) を参照。Worker比較は別ジョブ群。実機全般での保証はない。計測値は requestAnimationFrame のコールバック間隔。音声の途切れやGPUの実表示フレームを直接数えた値ではない。自動入力は予定打刻時刻を hit に渡すため、物理デバイスやOSでの入力消失までは検証できない。

## 原因と見送った案

- 初回の76回中59回が曲開始13秒以上16秒未満。ChromeのV8.GCIncrementalMarkingStartと大きく重なる例あり。[起動時刻の切り分け](https://github.com/physics11688/Beat-Paradise/actions/runs/52875083775) / [同一環境での再起動](https://github.com/physics11688/Beat-Paradise/actions/runs/52875895835)。前後約100ms単位で集計したレンダラのメジャーページフォルトも初回に集中した。すべての停止がGC由来とまでは確定していない。
- [Chrome実行ファイルだけを先読みした対照試験](https://github.com/physics11688/Beat-Paradise/actions/runs/52881747163)で4曲×入力有無の8回は25ms超ゼロ。通常のWebページからは使えない。強制GC、実行環境の事前加熱、長い待機、初回の測定除外をゲーム側の解決策にしない。
- [後読み・毎フレーム処理軽減](https://github.com/physics11688/Beat-Paradise/actions/runs/52884975899) と [Worker予備試験](https://github.com/physics11688/Beat-Paradise/actions/runs/52885611935) は各8曲で比較。[Worker全曲](https://github.com/physics11688/Beat-Paradise/actions/runs/52886045580) は `d73c29d`。JSヒープは約4.3MBまで減ったが、72回中64回が16〜22秒に移り、50ms以上は増えた。**Worker・譜面後読みは不採用。** 比較用HTMLへの変換はテスト側にのみ存在し、ゲーム本体は基準と同一。
- 過去に別の高負荷トレースで減点が1件あった。再現せず原因未確定。入力到着の遅れと音声時計への変換誤差を分けて扱う。遅延だけを理由に判定幅を緩めない。

## 再現手順と次の一手

リポジトリのルートから実行。単曲は Node 22、playwright-core 1.51.1、Chrome、docs/audio の manifest.json・sync.mp3・該当曲のMP3が必要。部分チェックアウト時は音源の有無を先に確認。次はLinux用の例。

```sh
node tests/perf-clean.cjs --validate
npm install --no-save --no-package-lock playwright-core@1.51.1
CHROME_BIN="$(command -v google-chrome)" TRACK=16 PERF_CPU=1 node tests/perf-clean.cjs
```

TRACKは0始まり。Summer Ride=16、Banner March=76、Neon Highway=4、Bass Parade=86。先に通常測定し、別環境で PERF_TRACE=1 を付けた詳細測定を行う。検証用コミットの参照には git show dbdb46b:.github/workflows/paired.yml などを使う。別ブランチのワークフローを転用する際は push 対象ブランチと paths を合わせる。基準の perf-clean.yml は複数曲が同居するため初回の比較には不適切。通常の全曲ペア試験は100ジョブ・200再生になる。

次は同じ4曲で実機の初回・再起動後を比較し、GitHubの使い捨て環境で観測した読み込み待ちが実機でも発生するか確認するのが有用。新案はまず少数曲で比較。見込みがあれば独立した初回条件で100曲へ拡大する。曲全体の25ms超・50ms以上・最長間隔・開始待ち・採点・実伴奏信号を確認し、停止が別の時刻に移っただけの変更は採用しない。
