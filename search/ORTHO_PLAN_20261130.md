# 直交制約（経路間の特徴の線形 CKA）の実装計画（2026-11-30）

FairNAS の supernet 学習に、経路間の特徴の直交制約を追加するための調査結果・計画・注意点。コードはまだ変更していない。

**依頼された仕様**
- 引数 `--ortho`（フラグ）と `--ortho_coef`（係数、デフォルト 0.1）を追加
- 各ステップで、まず m 本全経路の特徴を `torch.no_grad()` で計算しバッチ内で中心化
- 各経路を順に forward し、自経路の特徴と他経路の特徴の線形 CKA の平均を `ortho_coef` 倍して交差エントロピーに足す
- 勾配の累積と更新の仕方は既存の FairNAS の処理を変えない
- 経路間 CKA の平均値をエポックごとにログに出す。これは `--ortho` がなくても計算・出力する（比較用）
- `--ortho` なしの場合、学習の挙動は一切変えない

## 1. 1ステップで経路をm本使い、勾配を貯めて更新する流れ

該当箇所は[nas_manager.py:285](nas_manager.py#L285) の `warm_up()` です。1バッチごとに次の順で処理しています。

1. 学習率をcosineで設定し、勾配をすべて0にします（`net.zero_grad()` と `optimizer.zero_grad()`）。
2. `fair_paths()`（[nas_manager.py:247](nas_manager.py#L247)）で経路をm本作ります。
   - mは1つの層の候補の最大数で、Zeroありなら7です。
   - どの層でも、各候補がちょうど1回ずつ使われるように並べ替えます。候補が6つの層は、ランダムに1つ選んだ候補を2回使って7本にそろえます。
3. 経路1本ごとに、次の処理をm回くり返します。
   - `set_path(path)` で使う候補を決め、`unused_modules_off()` で使わない候補を外します。
   - `output = self.run_manager.net(images)` でforwardし、交差エントロピーを計算します。
   - `loss.backward()` で勾配を足し込み、`unused_modules_back()` で外した候補を戻します。
4. `fair_grad == 'mean'` のとき、`average_fair_grads(paths)` で、足し込んだ勾配を各パラメータが使われた回数で割ります。
5. `optimizer.step()` で1回だけ更新します。
6. エポックの最後に検証を行い、`Warmup Valid [...]` の行をログに出して、checkpointを保存します。

補足：
- 学習中は `MixedEdge.MODE = None` なので、各層で選ばれた候補1つだけが計算されます（[mix_op.py:145](modules/mix_op.py#L145)）。
- 1ステップの間は重みが変わりません。そのため、同じバッチを事前にforwardしておけば、各経路の本番のforwardと同じ特徴が得られます。

## 2. 分類層直前の特徴（グローバルプーリング後）を取り出す方法

**既存の関数では取り出せないので、変更が必要です。**

- supernetは、forwardを通常のネットワーク（`ProxylessNASNets.forward`、[proxyless_nets.py:83](models/normal_nets/proxyless_nets.py#L83)）からそのまま使っています。中身は stem → blocks → feature_mix_layer → global_avg_pooling → flatten → classifier の順です。
- 特徴を返す口はありません。DPP用の [cifar10_derive_archs.py:168](cifar10_derive_archs.py#L168) は、forwardの中身を手で書き写して特徴を取り出しています。この方法は学習ループには向きません。
- さらに、`run_manager.net` は `DataParallel` で包まれています（[run_manager.py:192](run_manager.py#L192)）。そのため、forwardの外から別の関数を呼ぶ形にはできません。

**提案**：`ProxylessNASNets.forward(x, return_features=False)` という引数を足し、Trueのときだけ `(logits, feature)` を返すようにします。

- 既定のFalseでは、今と同じ計算をして同じ値を返します。
- `DataParallel` は引数を各GPUの複製に渡し、返り値の組もまとめて返すので、そのまま使えます。
- 特徴の次元は1280です（feature_mix_layerの出力）。

## 3. 変更が必要なファイルと箇所

| ファイル | 変更内容 |
|---|---|
| [models/normal_nets/proxyless_nets.py](models/normal_nets/proxyless_nets.py#L83) | `forward` に `return_features` 引数を追加。既定の動作は変えない |
| [nas_manager.py](nas_manager.py#L285) | `warm_up(..., ortho=False, ortho_coef=0.1)` を追加。線形CKAの関数、BNの統計の保存・復元、事前のforward、損失への項の追加、CKAのログ出力 |
| [cifar10_fairnas_supernet.py](cifar10_fairnas_supernet.py) | `--ortho` と `--ortho_coef 0.1` を追加し、`warm_up()` に渡す。`supernet.config` には引数が自動で記録される |
| 実験用のキュー（例：`Exp9/queue.sh`） | Exp8と同じ設定に `--ortho` を足して実行 |

`fair_paths()`・`average_fair_grads()`・optimizerの更新は変更しません。

**warm_upの中の処理（--orthoあり）**

```
paths = fair_paths()
if ortho:
    BNの統計（running_mean / running_var / num_batches_tracked）を保存
    with torch.no_grad():                        # 事前のforward（train mode）
        for 各経路: set_path → unused_modules_off → (_, f) = net(images, return_features=True) → unused_modules_back
        others[k] = f - f.mean(0)                # バッチ内で中心化
    BNの統計を復元
for k, path in enumerate(paths):                 # ここからは既存の流れ
    set_path → unused_modules_off
    output, f = net(images, return_features=True)
    loss = CE(output, labels)
    if ortho:
        fc = f - f.mean(0)
        loss = loss + ortho_coef * mean_{j≠k} CKA(fc, others[j])
    loss.backward(); unused_modules_back()
    ログ用：f.detach() を保存
(average_fair_grads → optimizer.step() は既存のまま)
ログ用：m本の全ペア（Zeroありなら21組）のCKAを平均して、エポックごとに集計
```

- **線形CKA**：中心化した特徴X、Yについて ‖YᵀX‖²_F / (‖XᵀX‖_F ‖YᵀY‖_F) です。値は0〜1で、0は直交を表します。バッチ256、1280次元なら計算は軽いです。
- **勾配**：CKAの項の勾配は自分の経路のforwardにだけ流れ、他の経路の特徴は `no_grad` で計算するので流れません。共有の層（stem・head）にも流れますが、その勾配も既存の `average_fair_grads` で回数割りされるので、更新の仕方は仕様どおり変わりません。
- **--orthoなしのときのCKAのログ**：各経路の本番のforwardで得た特徴を、勾配を切って保存して使います。事前のforwardは行わないので、学習の挙動は変わりません。--orthoありでも同じ定義で計算するので、両者をそのまま比べられます。
- **ログの形式**：`Warmup Valid` の行は変えず、`Warmup CKA [e/E] mean x.xxx` のような別の行を足します。既存のログの読み取りを壊さないためです。

## 実装前に判断が必要な点・注意点

1. **事前のforwardでBNの統計が更新される問題（重要）**
   - train modeのままforwardすると、BNのrunning statsが、1ステップあたり余分にm回更新されてしまいます。
   - 計画では、事前のforwardの前後で保存・復元して、この影響をなくします。
   - eval modeでforwardする手もありますが、特徴が本番のforward（バッチの統計を使う）とずれるので勧めません。
2. **計算時間**：--orthoありでは、勾配なしのforwardが1ステップあたりm回増えます。supernetの学習時間は、約5.7時間から約7〜8時間に延びる見込みです。--orthoなしでは、ログ用のCKA計算だけなので、ほぼ変わりません。
3. **「挙動を一切変えない」ことの確認方法**：実装後、seedを固定し、cuDNNを決定的な設定にして数ステップ回します。変更前と変更後（--orthoなし）で、損失と更新後の重みがビット単位で一致することを確かめます。
4. **手法上のリスク（参考）**
   - 分類層は全経路で共有しています。その直前の特徴を経路間で直交させようとすると、精度と競合する可能性があります。
   - CKAの値は大きさとして0.5〜0.9程度と予想され、係数0.1なら損失に0.05〜0.09程度が加わります。交差エントロピー（約1〜4）に対して小さすぎないかは、最初の数エポックのログで確認します。
5. **比較の基準**：比較相手はExp8のsupernet（同じ正則化、--orthoなし）にするのが自然です。Exp8は今回のコード変更の前に学習したものなので、CKAのログがありません。CKAを比べるには、--orthoなしでもう一度学習するか、Exp8のcheckpointでCKAを測るだけのスクリプトを別に用意する必要があります。後者は学習中の推移は分かりませんが、最終的な値は比べられます。
