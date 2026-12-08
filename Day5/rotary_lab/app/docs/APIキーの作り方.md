## 🔑 API キーの作り方（すべて任意。無くても動きます）

キーは **コードやノートブックに書かず**、Colab 左の 🔑（シークレット）に登録します。登録のしかたはどのキーも同じです。

1. Colab の左端の 🔑 を開く → 「新しいシークレットを追加」
2. 「名前」に下の表の名前（例 `GEMINI_API_KEY`）、「値」にキーを貼る
3. **「ノートブックからのアクセス」をオン** にする（オフのままだとノートブックから読めません）
4. キーを足したら、そのキーを読むセルをもう一度実行する

| 名前 | 何に使う | どこで作る | 手順 | 無いとき |
|---|---|---|---|---|
| `GEMINI_API_KEY` | ⑥ Gemini に提案させる | Google AI Studio https://aistudio.google.com/apikey | Google アカウントでログイン → 「Create API key」→ 表示されたキーをコピー（キーは Google Cloud のプロジェクトにひも付き、利用上限や課金もそのプロジェクトで管理） | Claude → ローカル LLM → サロゲートモデル任せ に自動で切り替え |
| `ANTHROPIC_API_KEY` | ⑥ Claude に提案させる（Gemini が失敗したときの代わりにも） | Claude Console https://platform.claude.com/keys/api-keys （手順 https://platform.claude.com/docs/ja/get-api-key ） | Console にログイン（またはアカウント作成）→ API キーのページで「キーを作成」→ 名前・有効期限・ワークスペースを選ぶ → **キーは 1 回しか表示されない** ので、すぐコピーして 🔑 に登録。使った分の料金がかかるので、Console の請求設定でクレジットを確認 | Gemini・ローカル LLM・サロゲートモデル任せ で動く |
| `HF_TOKEN` | ⑥ Hugging Face の大きいモデルに提案させる、ローカル LLM のダウンロードを速く | https://huggingface.co/settings/tokens | Hugging Face にログイン → 「Create new token」→ 種類は **Fine-grained** で「Make calls to Inference Providers」にチェック（ダウンロードだけなら Read で可）→ コピー | Hugging Face の提案者を飛ばす。ローカル LLM はトークン無しでもダウンロードできる |
| `TABPFN_TOKEN` | ⑤ TabPFN（表データの基盤モデル） | Prior Labs https://platform.priorlabs.ai （公式手順 https://docs.priorlabs.ai/how-to-access-gated-models ） | ログイン（またはアカウント作成）→ **Licenses で TabPFN-3.5 のライセンスに同意**（同意しないと重みが取れない。TabPFN-4 は API 専用なので使わない）→ 同じアカウントで **API key** を作ってコピー → 🔑 に登録。ノートブックが `TABPFN_NO_BROWSER=1` を設定（Colab ではブラウザでのログインができないため）。ランタイムは **GPU** 推奨 | TabPFN だけ一覧から外して続ける |
| `LANGFUSE_PUBLIC_KEY`・`LANGFUSE_SECRET_KEY`・`LANGFUSE_BASE_URL` | ⑥ の探索を Langfuse の画面で見る | **日本リージョン** https://jp.cloud.langfuse.com （手順 https://langfuse.com/faq/all/where-are-langfuse-api-keys ） | ログイン → プロジェクトを作る（または選ぶ）→ Project Settings → **API Keys** → 「Create new API keys」→ 表示された Public key（`pk-lf-…`）と Secret key（`sk-lf-…`、**1 回しか表示されない**）をコピー。`LANGFUSE_BASE_URL` には `https://jp.cloud.langfuse.com` を登録（他のリージョンで作ったキーは日本リージョンでは使えない） | Trace を JSON ファイルに保存するだけ（送らない） |

**何も登録しなくても**、①〜⑤（TabPFN 以外）・⑦ MLflow・⑧ アプリはすべて動き、⑥ も「サロゲートモデル任せ」「ベイズ最適化」「ランダム」とローカル LLM（`USE_LOCAL = True`）で同じ流れを試せます。
キーを人に見せない・画面共有に映さない・ノートブックを共有するときにシークレットは一緒に渡らない（共有された人は自分のキーを登録する）、の 3 点に気をつけてください。
