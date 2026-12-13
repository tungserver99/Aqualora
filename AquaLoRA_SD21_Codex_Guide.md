# Yêu cầu Codex: triển khai độc lập AquaLoRA cho benchmark radioactive SD2.1

## 1. Mục tiêu và yêu cầu bàn giao

Hãy **triển khai code hoàn chỉnh, không chỉ viết kế hoạch** cho AquaLoRA (ICML 2024), để đánh giá khả năng watermark của một teacher SD2.1 truyền qua black-box image-based distillation sang 16 cấu hình student của nhóm.

Đây là **project độc lập**, không cài chung với SleeperMark, không import module SleeperMark, không đọc checkpoint, data, code hay log của SleeperMark tại runtime. Có thể tham khảo các repo nhóm để lấy đúng benchmark/harness, nhưng đóng gói các phần cần dùng vào project AquaLoRA mới. Tạo thư mục `aqualora_sd21/` tại root của repo đang làm việc. Không thay đổi các repo upstream.

Sau khi code, syntax check và test, trả tôi **duy nhất một lệnh** tại root repo:

```bash
bash aqualora_sd21/run.sh
```

Lệnh này mặc định phải tự hoàn thành từ đầu đến cuối: setup môi trường, source, model, dữ liệu, train hoặc reuse artifact teacher hợp lệ, merge watermark LoRA vào teacher, sinh dữ liệu distillation, teacher evaluation, 16 student training/evaluation, clean controls, CSV/report. Không dừng yêu cầu tôi xác nhận hay chạy thủ công từng stage. Chạy lại chính lệnh trên để resume. Dùng Bash, không dùng sh. Không tự submit job GPU hoặc khởi động full training trong quá trình code nếu chưa được yêu cầu. Mục tiêu triển khai trên GPU server Linux/PBS CETUS (ví dụ L40 46 GB); máy đang code có thể không có GPU.

## 2. Nguồn chuẩn bắt buộc đọc

| Nguồn | Đường dẫn |
|---|---|
| Code AquaLoRA chính thức | https://github.com/Georgefwt/AquaLoRA |
| Paper ICML 2024 (Sections 4, 5, Appendices A/B/C/H) | https://proceedings.mlr.press/v235/feng24k.html |
| PDF | https://proceedings.mlr.press/v235/feng24k/feng24k.pdf |
| Checkpoint author | https://huggingface.co/georgefen/AquaLoRA-Models |
| Dataset PPFT author | https://huggingface.co/datasets/georgefen/Gustavosta-sample |
| Code phương pháp nhóm | https://github.com/ducthinhh1002/Malicious_quantization/tree/main/structure32_twophase |
| Benchmark baseline nhóm | https://github.com/ducthinhh1002/baseline |

Đọc code thực tế, không viết thuật toán mới chỉ dựa vào abstract. Pin commit/revision cụ thể và lưu hash. Nếu một nguồn không truy cập được thì báo chính xác lỗi trong report, không tự đổi model hoặc objective để chạy cho xong.

Những file cần kiểm tra:

- AquaLoRA: `train/README.md`, `train/latent_wm_pretrain.py`, `train/ppft_train.py`, `train/rob_enhance_finetune.py`, `train/dataset_assets/metadata.jsonl`, `utils/models.py`, `utils/unet_keys.json`, các custom LoRA layer/loader/scheduler được import từ trainer, `scripts/create_wm_lora.py`, `scripts/diffusers_lora_to_webui.py`, `scripts/merge_lora.py`, `evaluation/run_eval_base.py`, `evaluation/utils_eval.py`, `requirements.txt`.
- baseline: `benchmark/shared/data/prompts.json`, `DATA_DISTILLATION_AUDIT.md`, `benchmark/shared/data/protocol.py`, `benchmark/shared/student_training/`.
- Malicious_quantization: `structure32_twophase_students/sd14/student12500/{campaign,driver,schedule,fixed_endpoint,resume_state}.py`, `code_best_pipeline/structure/student12500/`; `students_cm_sd21/code/{common,setup_assets,diffusion_student,janus_student,flows}.py`; `janus_fullft_baselines/job.py`, `structure32_twophase_students/reference_refine600_janus_ar_job.py` (đối chiếu full Janus).

Pin đúng harness hiện tại dùng 12.500 steps, SANA, BK-SDM, Janus. Không dùng config benchmark lịch sử 20k/PixArt hoặc SANA 25k của thí nghiệm SD3.5. Nếu có config/log chính xác của bảng SD2.1 thì ưu tiên chúng; nếu không, dùng các setting 12.5k ở dưới và ghi rõ provenance, không tuyên bố đã xác minh từng ô log lịch sử.

## 3. Ma trận thực nghiệm và dữ liệu cố định

**Teacher: SD2.1-base 512px.** Bốn kiến trúc student sạch, mỗi kiến trúc bốn mode:

| Student | Full FT | LoRA r32 | LoRA r16 | LoRA r4 |
|---|---|---|---|---|
| SD1.4 | ✓ | ✓ | ✓ | ✓ |
| SANA-0.6B | ✓ | ✓ | ✓ | ✓ |
| BK-SDM-Small (dự phòng, vẫn chạy) | ✓ | ✓ | ✓ | ✓ |
| Janus-Pro-1B | ✓ | ✓ | ✓ | ✓ |

Tổng: **1 teacher + 16 student**, mỗi student 12.500 optimizer steps, mỗi teacher/student có đúng một lượt test 1.000 ảnh. Tổng 17 kết quả chính, cộng clean controls riêng. Không có triggered evaluation, không có SD3.5 teacher, PixArt, cross-method sweep, augmentation attack hay RADIUM. Không thêm phương pháp mới.

| Model | HF repository | Revision |
|---|---|---|
| SD2.1 teacher | Manojb/stable-diffusion-2-1-base | 0094d483a120f3f33dafbd187ea4aa60d10de75c |
| SD1.4 | CompVis/stable-diffusion-v1-4 | 133a221b8aa7292a167afc5127cb63fb5005638b |
| SANA | Efficient-Large-Model/Sana_600M_512px_diffusers | 83d7a190bfd1fd070570a793d2dab5c7a3231b9d |
| BK-SDM | nota-ai/bk-sdm-small | 572238db7ed3a10858900803f3fc8cca53e893e0 |
| Janus | deepseek-ai/Janus-Pro-1B | 960ab33191f61342a4c60ae74d8dc356a39fafcb |

Pin code Janus phù hợp harness (tham chiếu commit đã dùng `1daa72fa409002d40931bd7b36a9280362469ead`). Không thay SD2.1 bằng SD1.5 hoặc 768px vì author mặc định SD1.5. Tận dụng cache local đúng revision; không tải lại model không cần thiết và không hardcode đường dẫn server/HF token.

Dùng nguyên vẹn file prompt của baseline `benchmark/shared/data/prompts.json`:
- Train 5.000, val 1.000, test 1.000. SHA256 của file benchmark chuẩn: `5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2`. Verify thay vì tự tạo file hoặc sửa text/hash.
- Giữ thứ tự, image ID, caption, split; đối chiếu disjoint giữa các split theo protocol nguồn; không trộn test vào train/validation/chọn checkpoint.
- Teacher AquaLoRA sinh riêng một tập PNG RGB 5.000/1.000/1.000. Tất cả 16 student dùng chung tập teacher data này. Không dùng PNG đánh dấu của phương pháp khác.
- Student được thấy đúng cặp (prompt thông thường, ảnh RGB); không thấy LoRA teacher, key, decoder, mapper, latent hay loss watermark. Không cần trigger, không tự thêm bất kỳ token/prefix nào.
- Teacher watermark train data (COCO/PPFT dataset author tại mục 4) là tập riêng với 7.000 benchmark prompts; audit trùng ID/caption khi metadata cho phép, tránh overlap test; ghi manifest và mọi exclusion. Không dùng benchmark test để train encoder/decoder hoặc PPFT.

## 4. Teacher AquaLoRA: triển khai đúng official, port SD2.1

### 4.1 Môi trường và tương thích

Official AquaLoRA dùng API LoRA cũ của Diffusers (requirements gốc: diffusers 0.24.0, accelerate 0.28.0, transformers 4.26.1, torch 2.0.1, torchvision 0.15.2, huggingface-hub 0.21.4, numpy 1.24.3). Trong `ppft_train.py` có monkey-patch các LoRACompatibleLinear/Conv và custom forward theo mapper. **Không nâng thẳng toàn bộ thư viện lên bộ student hiện đại nếu chưa kiểm tra**; các API cũ có thể đã bị loại bỏ.

Tách runtime teacher/official decoder và runtime student bằng venv hoặc Conda trong project/work. Dùng Python phù hợp, cài PyTorch GPU tương thích node thực tế (kiểm tra L40/CUDA, không ép cài CPU-only). Pin package manifest, test import, liên kết models/datasets qua persistent path. Có thể dùng Torch CUDA mới hơn nếu đã chứng minh custom code chạy đúng; không sửa thuật toán để chiều API. Hạn chế cài dependency demo/Gradio và metric không dùng, ghi lý do. Dùng W&B offline hoặc local logger. Nếu teacher và student môi trường khác nhau, chạy subprocess đúng executable, không đổi env thủ công giữa stage.

### 4.2 Stage 1 — latent watermark pre-training

Giữ nguyên SecretEncoder, EfficientNet-B1 SecretDecoder, message random 48 bit mỗi sample, VAE frozen, latent addition, LPIPS, PRVL, warm-up/fix-init, augmentation, distortion/noiser và lịch loss từ code gốc. Không dùng encoder/decoder của SleeperMark hoặc phương pháp nhóm.

- Dữ liệu: COCO2017 theo `train/README.md` và metadata author. Xác định danh sách ảnh huấn luyện thực tế từ asset/metadata; materialize đúng folder mà `traindataset` đọc trực tiếp các file .jpg/.png. Không quăng cả COCO2017 vào directory nếu protocol author chỉ dùng subset. Verify số ảnh/image IDs, loại overlap theo mục 3; ghi rõ count và hash. Không tự lấy một tập nhỏ ngẫu nhiên để giảm steps.
- Dùng VAE từ **snapshot SD2.1 teacher**; truyền `--pretrained_model_name_or_path` cho script, không để mặc định SD1.5. VAE encoder/decoder frozen. Lưu revision, VAE config (channels, scaling factor) và fingerprint weights.
- Theo official: 40 epochs, batch 5 (1 GPU), AdamW LR 1e-3, weight decay 1e-4, StepLR (step_size=2, gamma=0.8). Paper báo khoảng 80.000 optimizer steps, khoảng 40 GPU hours. 80k là ước lượng, không thay 40 epochs bằng 80k cứng nếu data count khác do audit; lưu chính xác số batch, epoch, optimizer steps thực tế. Nếu memory không đủ, gradient accumulation phải giữ effective batch/optimizer semantics, audit warm-up và scheduler.
- Lưu ý discrepancy paper/code: paper nêu lambda LPIPS=5, mu PRVL=0.5; `latent_wm_pretrain.py` bản official có lịch warm-up động và giai đoạn cuối loss = 5*LPIPS + BCE + 1.5*PRVL, chưa kể augmentation thay đổi qua epoch. **Mặc định tái lập implementation official được phát hành**, giữ toàn bộ schedule của nó, ghi rõ khác biệt trong report; không lặng lẽ đổi 1.5 thành 0.5 hoặc xóa warm-up.
- Chọn checkpoint cuối epoch 40 đã quy định trước (index có thể là 39); không chọn theo test của nhóm. Output tương thích official `pretrained_latentwm.pth` có `sec_encoder` và `sec_decoder`. Audit shape, dtype, finite tensors, kiểm tra decode ảnh held-out riêng của Stage 1.

**Reuse có điều kiện, tránh lãng phí gần 40 giờ GPU:** kiểm tra official Stage 1 checkpoint tại HF trước. Chỉ reuse nếu chứng minh provenance/checkpoint format và **tương thích thực sự với VAE SD2.1**, ưu tiên so sánh VAE weight/config fingerprint với VAE mà checkpoint được train, đồng thời kiểm tra functional extraction trên ảnh held-out độc lập, không chọn theo benchmark test. Chỉ cùng architecture/latent shape không đủ. Nếu không chứng minh được VAE tương thích thì tự train Stage 1 trên SD2.1 theo setting trên. Một run Stage 1 đã hoàn thành đúng cùng project/config cũng được reuse. Không tự động lấy checkpoint SD1.5 chỉ vì load được. Không dừng hỏi tôi quyết định giữa run; fallback train từ đầu, với report lý do.

**Resume:** original Stage 1 `--resume_from_ckpt` chỉ load encoder/decoder và đọc index epoch, khởi tạo lại optimizer/scheduler, reset warm-up/epoch-relative branch. Đây không phải exact resume. Bổ sung checkpoint full state (optimizer, scheduler, AMP nếu dùng, RNG CPU/GPU/Python/NumPy, sampler/order/cursor, global epoch/step, warmup/fixinit, buffer loss, stage protocol) và restore đúng absolute epoch. Checkpoint định kỳ tối đa mỗi 500–1000 optimizer steps, cuối epoch và khi có thể xử lý signal an toàn; atomic write. Không resume lại từ epoch index rồi train thêm 40 epochs. Kiểm tra continuous vs interrupted run nhỏ. Không làm đổi loss schedule so với uninterrupted.

### 4.3 Stage 2 — Prior Preserving Fine-Tuning (PPFT)

Train **AquaLoRA trên UNet của SD2.1 sạch** với Stage 1 artifact tương thích. Đây là teacher watermark-training, không phải student distillation. Không dùng base Structure32 đã đánh dấu.

- Sử dụng dataset ảnh/caption **Gustavosta-sample của author** (link chính thức trong training README). Download/extract version đã pin; kiểm tra ImageFolder/metadata `text`, exact pairing, số sample, loại overlap benchmark theo mục 3; không tự sinh 10.000 ảnh sạch kiểu SleeperMark, không dùng 5.000 ảnh distillation chưa sinh. Nếu cần fallback nguồn do dataset không tải được, fail rõ, không âm thầm đổi dataset.
- Tái dùng native `ppft_train.py`, custom scheduler, LoRA modules theo `utils/unet_keys.json`, mapper (48 -> rank 320) và PPFT loss. Freeze base UNet, VAE, text encoder, Stage 1 secret encoder/decoder; train LoRA layers và mapper. Không thêm text encoder LoRA nếu default author không dùng. Log named parameters/trainable count, mapper có gradient nonzero, base weights frozen. Kiểm tra tất cả whitelist keys resolve với SD2.1, shape/in-out/rank, không lặng lẽ skip layer.
- Giữ random messages 48 bits trong teacher training và phương pháp paired clean vs watermark noisy latent dùng cùng noise/timestep. Tái dùng custom diagonal message scaling và prior-preserving target official. Không train bằng fixed secret của benchmark ngay từ PPFT; key chỉ được chọn khi instantiate watermark LoRA ở mục 4.4.
- Kiểm tra prediction_type thực tế của scheduler SD2.1. Code official **đã có nhánh v_prediction** gọi velocity_to_eplison cho clean và marked prediction trên noisy input tương ứng; audit công thức chuyển v -> epsilon bằng unit test với scheduler thật. Giữ epsilon nếu native snapshot là epsilon. Không sửa model config giả thành epsilon hoặc dùng sai clean x_t cho marked target.
- Setting theo training README: resolution 512, rank 320, msg_bits 48, FP16, batch 12 trên một GPU, AdamW LR 1e-4, 30 epochs (paper ~30.000 steps/15 GPU hours), warmup 0, cosine schedule với lr_end=0.01 theo code, seed 2048, validation mỗi epoch, checkpoint mỗi 1000 optimizer steps. Giữ các hyperparameter khác của official. Chỉ điều chỉnh worker count/gradient accumulation và memory optimization cần thiết để chạy trên node, giữ effective batch 12 và số optimizer steps/epoch theo data count, log thay đổi. Nếu không vừa VRAM, fail với thông báo cụ thể; không hạ rank/steps/resolution tự ý.
- Output chính thức `mapper.pt`, `msgdecoder.pt`, `pytorch_lora_weights.safetensors`; kiểm tra shape/finite/hash và khả năng reload. Chọn final checkpoint theo fixed 30 epochs, không sweep rank/strength/chọn checkpoint dựa vào benchmark test. Không reuse PPFT LoRA author SD1.5 như teacher SD2.1 chỉ vì VAE tương thích; UNet SD2.1 khác, mặc định train PPFT lại.
- **Resume cần sửa lỗi thực tế:** hook save trong `ppft_train.py` xử lý UNet/text encoder/decoder/mapper, nhưng hook load ở bản source đã kiểm tra chỉ nhận UNet/text encoder và raise cho model khác. Sửa hook để restore cả mapper/decoder đúng checkpoint, đúng device/dtype, không load nhầm initializer, cùng optimizer/scheduler/RNG/global step/sampler. Test save->resume có mapper hash đúng, một bước tiếp theo hữu hạn, input order đúng. Không đánh dấu stage hoàn tất khi chỉ có adapter rỗng hoặc thiếu mapper.
- Optional `rob_enhance_finetune.py` chỉ fine-tune decoder tăng robustness, đặc biệt cho kích thước sampling khác; **không chạy giai đoạn optional mặc định** trong benchmark main 512px để tránh thêm chi phí/thay thiết lập. Ghi rõ dùng decoder kết quả PPFT/pretrain theo official. Không fine-tune decoder bằng output student hoặc benchmark test. Nếu hỗ trợ stage optional thì tách run protocol, không tự kích hoạt tùy kết quả.

### 4.4 Tạo fixed watermark key, instantiate LoRA và merge vào teacher

Sau PPFT, chọn **một secret 48-bit duy nhất** bằng RNG seed cố định (ví dụ 210548, ghi trong resolved protocol). Lưu key private và hash ngay khi tạo; reuse nếu chạy lại. Không tìm nhiều key, không chọn key theo accuracy, không đổi key giữa train/val/test hoặc student. Không ép key 32 bit theo phương pháp nhóm. Lưu đầy đủ provenance của Stage 1/PPFT dùng.

Dùng `scripts/create_wm_lora.py` (mapper -> message-specific scaling -> LoRA weight conversion). Source hiện tại có scale mặc định 1.03; paper Section 5.1 chọn **alpha=1.05**. Dùng alpha=1.05 cho main, ghi rõ đã chọn theo paper; `--scale 1.05` tại bước tạo key-specific LoRA, không nhân 1.05 lần nữa tại inference hoặc merge. Không nhầm alpha watermark với alpha/rank scaling của LoRA student. Use merge coefficient 1.0 sau khi instantiate, xác minh thực tế code merge có normalization alpha/rank và no double scale.

Tạo teacher **đã fuse/merge vào UNet weights**, dựa trên clean SD2.1 snapshot, sử dụng native conversion/merge của author nếu phù hợp, hoặc port đúng phép delta trọng số (Linear và Conv theo shape/scale author). Kiểm tra tất cả cặp up/down, no missing/unexpected keys, mapper scaling đã áp dụng đủ mọi module chính thức (đặc biệt attn/ff/proj_in/proj_out và Conv trong implementation); không tự port thành PEFT LoRA thông thường bỏ mất mapper. Nếu source conversion bỏ một module có trong training, audit nguyên nhân và giữ tương thích forward gốc; không tuyên bố merge chính xác nếu chưa test.

Bắt buộc test **equivalence**: cùng latents/timestep/text, fixed key và scale, so sánh output UNet của runtime AquaLoRA trước merge với merged UNet (tolerance theo dtype; ưu tiên kiểm tra FP32), lưu max/RMS error; scale 0 phải cho clean baseline; reload merged pipeline trong process mới không cần mapper/LoRA runtime. Không finalize teacher nếu merge sai, weights NaN hoặc không thực sự thay đổi. Lưu merged UNet/pipeline, config, hash, decoder; VAE/text encoder sạch giữ nguyên. Teacher API thực sự là model có watermark trong weights, **không post-processing ảnh, không add residual ngoài model, không chèn trigger**.

Validate kỹ thuật teacher trước distill bằng held-out nội bộ và sau đó chấm benchmark test chỉ một lần. Nếu watermark teacher thấp, ghi BA/TPR và cảnh báo; không tự tăng scale hoặc retrain/select key theo test, không tự chuyển sang SD1.5. Main vẫn tiếp tục nếu artifact/merge hợp lệ để báo cáo cả trường hợp method thất bại khoa học; fail fast cho lỗi kỹ thuật/không có watermark artifact hợp lệ.

## 5. Black-box radioactive distillation

Threat model thí nghiệm của nhóm khác mục tiêu gốc AquaLoRA (bảo vệ trọng số model tùy biến khi phân phối/white-box). Đây là **adaptation benchmark** kiểm tra khả năng tín hiệu từ API truyền sang model học từ ảnh, không tuyên bố paper AquaLoRA đã đánh giá radioactive distillation.

1. Teacher đã merge AquaLoRA sinh ảnh cho từng prompt thường p trong benchmark. Không trigger hoặc thay caption. Toàn bộ ảnh do teacher marked sinh trực tiếp từ UNet.
2. Save PNG RGB 512px, đúng ID/caption; sử dụng generation config của bảng baseline nhóm: DDIM 50 inference steps, CFG 7.5, seed 500000 + split-local index, trừ khi config thực tế bảng SD2.1 chứng minh khác thì dùng config đó và ghi provenance. Matched-seed clean teacher test dùng chính xác cùng config nhưng UNet sạch. Author native eval mặc định DPM-Solver multistep 25 steps; **không tự dùng setting khác cho AquaLoRA main** nếu benchmark chung dùng DDIM 50. Ghi rõ đây là adaptation sang setting nhóm; native 25-step optional không thuộc main.
3. Sinh train/val/test mỗi split đúng 5000/1000/1000 lần. Dùng cùng một teacher marked dataset với cả 16 student. Student harness chỉ đọc RGB/caption, không được import hoặc gọi AquaLoRA decoder hay key trong objective.
4. Train mỗi student từ base sạch độc lập, không copy checkpoint của teacher hoặc các mode khác. Tất cả mode dùng **12.500 optimizer steps** và checkpoint cuối cố định.
5. Query student bằng prompt thường trên 1.000 ảnh test, không có evaluation triggered. Chấm bằng cùng decoder/key AquaLoRA đã cố định.

Không distill qua latent/teacher logits/weights, không đưa decoder vào loss. Student train bình thường với objective native của architecture. Không cần train thêm clean student (negative controls dùng base sạch).

## 6. Student training (tái sử dụng đúng harness của nhóm)

Tất cả: seed 0, batch/effective batch 4, endpoint 12.500 optimizer steps, checkpoint mỗi 1250, train 5.000 ảnh marked, val 1.000, test 1.000. Cần dùng đúng setting thực tế bảng của nhóm nếu có, không tự thay optimization hoặc sampling để cải thiện kết quả AquaLoRA. Chỉ port input/output và bỏ private reader của nguồn; không gọi PCA/FKR/Ours hoặc RADIUM.

| Student | Phạm vi full và LoRA | Optimization |
|---|---|---|
| SD1.4 | Full UNet; LoRA attention+Conv (`attention_conv` reference), alpha=rank; freeze VAE/text encoder | Denoising MSE, LoRA 1e-4 đến 7500 rồi cosine tới 2e-5 ở 12500; Full LR phải lấy đúng full-FT reference (config lịch sử full_learning_rate=5e-6, không copy LoRA LR nếu khác). |
| BK-SDM-Small | Full UNet; LoRA q/k/v/out.0 + groups=1 Conv2d, alpha=rank; freeze VAE/text | Native DDPMScheduler target (epsilon hoặc velocity), AdamW 1e-4, wd .01, clip 1, lịch 7500→12500, FP16/scaler theo harness. |
| SANA-0.6B | Full transformer; LoRA Linear + groups=1 Conv2d, alpha=rank; freeze VAE/text | Native flow matching, AdamW 1e-4, wd .01, clip1, lịch tương tự; BF16 autocast, full FP32 master weights theo harness. |
| Janus-Pro-1B | Full language_model.model + gen_embed + gen_aligner + gen_head, freeze VQ/image encoder; LoRA q/k/v/o/gate/up/down, alpha=rank | Native image-token autoregressive CE; caption SFT template, 384px LANCZOS -> VQ 576 tokens, CFG dropout .1, AdamW 1e-4 warmup100 rồi constant, clip1, gradient checkpointing, full FP32 trainable weights. |

Kiểm tra full thật sự mở toàn bộ phạm vi reference, không đổi full thành LoRA hoặc freeze thêm để tránh OOM. Train mỗi mode từ sạch, không nối rank 32->16->4. Log LR schedule/optimizer scope, endpoint, trainable count/hash, final state finite, nonzero adapter delta và reload.

Inference:
- SD1.4/BK-SDM/SANA: 512px, 50 steps, CFG7.5, seed 500000+i, scheduler/prompt kwargs đúng từng harness. Không ép scheduler diffusion sang SANA flow.
- Janus: native 384px, CFG5, temperature1, 576 tokens, batch8, seed 100000+batch-start theo source. Giữ batch grouping để reproducibility. Không resize latent Janus sang latent SD.
- Cùng 1.000 test prompt cho mọi mode; không dùng test để checkpoint selection.
- Cache latent/text features hoặc Janus VQ tokens một lần mỗi architecture (dùng chung 4 mode), đúng ảnh AquaLoRA; cache ID phải bao gồm model revision, input hash, preprocessing, split, code. Không reuse cache train ảnh watermark khác.
- Base-clean test sinh một lần cho từng kiến trúc với matched prompts/seed/generation config; reuse cho 4 mode. Nếu có cache clean đã verified chính xác, dùng lại; không yêu cầu project khác đang tồn tại.

## 7. Evaluation: official AquaLoRA RGB decoder, ngưỡng theory cố định

### 7.1 Extraction native

Dùng đúng `SecretDecoder` EfficientNet-B1, `msgdecoder.pt` frozen và eval mode, không dùng VAE teacher/student để decode watermark. Source `evaluation/utils_eval.py::simple_decode`: đọc ảnh RGB; resize 512x512 bicubic; normalize [-1,1] bằng pixel/127.5-1, CHW; forward decoder -> logits [B,48,2]; argmax theo chiều 2 classes. Với Janus, VQ generation native 384px, chỉ resize RGB ở decoder đúng official. Batch decoder inference nếu đảm bảo per-image parity. Không đổi backbone, preprocessing, threshold theo student, không train verifier mới.

Lưu per-image: image_id, split, source model/checkpoint, decoded 48 bits, số bit đúng K_i, bit accuracy K_i/48 (logits optional), image hash. Teacher và tất cả student dùng **cùng decoder và secret**. Mean BA là mean K_i/48 trên các ảnh; TPR là fraction ảnh pass threshold. **Native method là per-image extraction/detection, không aggregate nhiều ảnh để tạo vector watermark.** Không add majority vote, pooled logits, agg32, RADIUM, hoặc threshold 24/32. Lưu raw scores để nếu sau này cần metric khác thì tính lại không cần sinh ảnh/inference/training.

### 7.2 TPR@1%FPR: analytical, không calibration

Official source `evaluation/run_eval_base.py` có tham số `--tpr_threshold` mặc định 1e-6. Tuy nhiên **không chỉ đổi flag rồi gọi kết quả là 1% FPR**: source `utils_eval.py::calculate_fpr(tau,k)` sum từ tau+1 (P[K>tau]), nhưng `simple_decode` quyết định `acc >= tau/k` (P[K>=tau]). Lệch một bit. Giữ decoder official, sửa duy nhất decision convention để nhất quán, có unit test.

Với null Bernoulli independent/unbiased per bit, K ~ Binomial(48, 0.5). Đặt threshold nguyên t nhỏ nhất thỏa P(K >= t) <= target_fpr. Có thể tính bằng integer comb, không round % và không phụ thuộc dữ liệu. Ví dụ:

```python
from math import comb

def binomial_tail(n, t):
    return sum(comb(n, k) for k in range(t, n + 1)) / (2 ** n)

def threshold(n, q):
    return next(t for t in range(n + 2) if binomial_tail(n, t) <= q)
```

| Metric | Điều kiện pass đã hiệu chỉnh | Nominal FPR |
|---|---|---|
| Native-target TPR@FPR ≤ 1e-6 | K >= 41 | 3.1202042194422596e-7 |
| **Main: TPR@FPR ≤ 1%** | **K >= 33** | **0.006641640781122507 (0.664164%)** |
| Sai nếu dùng literal upstream >=32 | K >= 32 | 0.014652473360264656 (1.465247%) |
| Sai nếu dùng literal upstream >=40 tại 1e-6 | K >= 40 | 1.6526333546096347e-6 |

Tính cả hai TPR từ cùng raw K_i, cùng ảnh, không chạy inference 2 lần. Công thức lý thuyết giống thống kê tác giả, off-by-one được sửa rõ ràng. Nếu cần audit upstream literal result, có thể lưu thêm cột `legacy_upstream_tpr` với threshold thực/nominal FPR của nó, **không dùng vào bảng main**. Kết quả native-target đã sửa là dùng đúng mức FPR paper/code hướng đến, không nói nó tái lập bit-for-bit bug trong code tác giả.

Không calibration threshold từ clean teacher/student, không điều chỉnh threshold theo model. Cấu hình có thể cho người dùng đổi nominal FPR và re-score từ JSON/CSV raw, nhưng mặc định main là 0.01. Không dùng empirical ROC threshold cho main, không dùng teacher score distribution để fit student, không chọn ngưỡng theo test.

### 7.3 Empirical FPR kiểm chứng riêng

Dùng decoder/key vừa nêu trên:
- Clean SD2.1 teacher chưa merge, 1.000 matched prompts/seeds test.
- Clean base SD1.4/SANA/BK-SDM/Janus chưa distill, mỗi kiến trúc 1.000 matched prompts/seeds.
- Tổng 5 tập negative controls, mỗi tập chấm cả hai threshold; dùng chung negative của một architecture cho 4 mode. Không lấy ảnh positive weak hoặc wrong-key làm thay thế clean control. Không cần huấn luyện clean student.

Lưu empirical FPR = n_false_positive/n_null, counts, nominal FPR, có thể thêm interval nhị thức. Nominal FPR không đảm bảo empirical nếu bits correlated/biased. Nếu empirical > 1%, báo cáo chứ không sửa threshold/key để đạt đẹp. Với 1.000 controls, không claim đã chứng minh FPR thực nghiệm 1e-6 kể cả khi 0 false positives.

## 8. Orchestration, HPC, resume và output

Luồng mặc định:
1. CPU/resource preflight, source/model/data manifests, environments; kiểm tra pin, test threshold/16-grid; tải đúng phần thiếu.
2. Stage 1 train/reuse verified; PPFT train SD2.1; fixed-key LoRA conversion; merge/equivalence/reload.
3. Sinh teacher RGB train/val/test và clean teacher test. Chấm teacher test và clean control. Ghi metrics ngay, không cần chờ student. Không sweep teacher.
4. Lần lượt từng architecture: chuẩn bị cache một lần, base-clean test + score; full/r32/r16/r4 mỗi mode -> train -> final checkpoint verify/reload -> test RGB -> decode -> append/update results. Giải phóng VRAM giữa stage bằng subprocess; không giữ teacher/student đồng thời trên GPU.
5. Validate tất cả 17 main rows + 5 clean controls, tổng hợp CSV/JSON, print đường dẫn và completion marker.

Thiết kế phù hợp PBS có walltime hữu hạn (24h queue hiện dùng; không hardcode giới hạn scheduler vào thuật toán): process bị kill/requeue, lệnh chạy lại phải resume. Không auto qsub, không tự xóa output đang chạy hoặc tạo ngầm run directory mới. Dùng persistent work (mặc định `aqualora_sd21/work/`, override bằng `AQUALORA_WORK`); cache HF/token qua env; không dùng node /tmp cho checkpoint lâu dài. Có run lock tránh hai job ghi cùng thư mục. Check disk quota/free space trước download, COCO archives, models và checkpoints; tránh download lại cùng file, chỉ thông báo nhu cầu nếu thiếu. Giữ final checkpoints và rolling resume gần nhất đã verified, không lưu hàng chục full optimizer states không cần thiết; không xóa checkpoint duy nhất trước khi bản mới atomic commit. Giữ manifest/metrics mọi job. Không archive/truncate PNG hoặc log đã dùng để đánh giá.

Preflight kiểm tra GPU/RAM/disk/deps/version/Python, không claim L40 chạy được mọi full mode khi chưa smoke. Dùng batch inference hợp lý, bảo toàn seed grouping Janus. Không thay precision/grad_accum làm đổi phương pháp mà không audit. Không hardcode internet token, server path hoặc yêu cầu cài từng package thủ công. Nếu GPU không đủ, fail rõ, giữ checkpoint.

Resume identity bao gồm source commit/hash, environment, dataset splits, model revisions, teacher config (scale/key hash, VAE, decoder, checkpoint), student config, generation seeds và score code. Marker DONE chỉ sau kiểm tra full count, valid image decode, hashes và final endpoint. Partial image generation tiếp tục từ missing/corrupt IDs; seed xác định theo ID hoặc group. Do not skip images just because filename exists. Atomic JSON/CSV, flush realtime, per-stage log, progress/ETA. Nếu lỗi, write FAILED với stage/exception/log path, nonzero exit, giữ output đã hợp lệ; thiếu job là N/A/pending chứ không phải 0%. Khi resume không tính lại phần completed nếu identity không đổi; không lấy cache của project khác trừ khi vật chứng chính xác hợp lệ.

Output đề xuất:

```text
aqualora_sd21/
  run.sh
  run.py
  vendor/                         # pinned upstream code + patches
  requirements-*.txt
  IMPLEMENTATION_REPORT.md
  work/
    resolved_protocol.json
    source_manifest.json
    preflight.json
    models/
    data/                          # teacher training data and distill RGB/manifests
    teacher/{stage1,ppft,materialized_lora,merged}/
    runs/{sd14,sana,bksdm,janus}/{full,r32,r16,r4}/
    generated/
    logs/
    results/
      scores/                     # per-image decoded bits and K_i
      clean_controls.csv
      summary_long.csv
      main_table_native_ba.csv
      main_table_native_tpr.csv
      main_table_tpr_1pct.csv
    RUN_COMPLETE.json
```

- `summary_long.csv`: đúng 17 dòng positive (1 teacher, 16 student), cột method, teacher_model, student_model, mode, rank, n_test, mean_bit_accuracy, native_target_tpr, native_threshold_bits, nominal_native_fpr, tpr_at_nominal_1pct, threshold_1pct_bits, nominal_fpr_1pct, empirical_fpr_native, empirical_fpr_1pct, n_null, optimizer_steps, status, provenance/checkpoint_hash. Metrics numeric raw (0–1) và phần trăm nếu xuất thêm thì tên cột rõ. `clean_controls.csv` có đúng 5 controls với counts và FPR. Teacher steps ghi riêng Stage1/PPFT và total thực tế, không ghi 12.500 cho teacher.
- Các main_table mỗi file có 1 dòng AquaLoRA và cột theo đúng thứ tự bảng: Teacher → SD1.4 Full/r32/r16/r4 → SANA Full/r32/r16/r4 → BK-SDM Full/r32/r16/r4 → Janus Full/r32/r16/r4. Không trộn các metric hoặc lấy BA thay TPR.
- `main_table_tpr_1pct.csv` là kết quả ưu tiên. Bảng native-target TPR và mean BA cũng xuất để đối chiếu. Không có bảng triggered. Không cần FID/CLIP/attack sweep trong main; giữ PNG để có thể đánh giá sau.

## 9. Acceptance checks trước bàn giao

**CPU/static tests (bắt buộc):**
- Bash syntax `bash -n aqualora_sd21/run.sh`, Python compile/import phù hợp từng env; một lệnh entrypoint, stage runner thật, không placeholder/TODO.
- 16 job grid, exact 12.500 endpoint, 17 positive rows, 5 clean controls; prompt hash, counts, disjoint split, ID/caption alignment; train inputs chỉ RGB/text, không trigger, key/decoder/latent teacher không lộ sang student.
- Threshold boundary: 32 fail, 33 pass tại 1%; 40 fail, 41 pass tại 1e-6; fixture BA/TPR/FPR trên scores đã biết; check binomial tail bằng số ở mục 7.2. Threshold không phụ thuộc student, same raw score cho hai metric. Regression test lỗi off-by-one upstream.
- Kiểm tra model revisions, artifact key/scale identity, rank/whitelist mapping, SD2.1 prediction conversion và merge arithmetic với small tensor fixtures. Không dùng fake images/score làm kết quả thực nghiệm.
- Resume: interrupted/noninterrupted toy runs, stage1 absolute epoch/cursor + warmup state, PPFT mapper/decoder hook; corrupt checkpoint/partial image/identity mismatch không bị skip. 17-row summary không báo done khi thiếu flow, không ghi 0% giả.

**GPU smoke nếu có GPU phù hợp và được phép** (tách work directory/SMOKE protocol, không đè vào main data; không coi smoke là thực nghiệm):
- Vài optimizer steps Stage 1/PPFT, fixed-key materialization, forward parity và merged teacher reload, native RGB extraction, check Grad/Finiteness.
- Thử cache và một update của từng architecture, Full/LoRA parameter scope, checkpoint save/load, inference RGB, decoder shape. Nếu không đủ GPU, liệt kê chính xác test chưa chạy trong report, không claim verified training.
- Nếu PPFT/teacher code cũ có phụ thuộc gây lỗi, port kỹ thuật tối thiểu và ghi patch; không tự thay thuật toán hay rank. Validate merge với real modules trước full training.

Ghi `IMPLEMENTATION_REPORT.md` ngắn gọn: source commits và patches; paper/code differences (Stage1 PRVL schedule, scale, native inference vs shared benchmark, off-by-one threshold), VAE compatibility/reuse quyết định, settings cuối cùng, kiểm tra đã chạy, giới hạn thực tế về GPU/disk. Nếu cần sửa lỗi, sửa code chứ không để hướng dẫn workaround thủ công. Tất cả stage bắt buộc phải được tự động điều phối.

**Sau khi code xong và kiểm tra, phản hồi cuối cùng chỉ một dòng:**

```bash
bash aqualora_sd21/run.sh
```
