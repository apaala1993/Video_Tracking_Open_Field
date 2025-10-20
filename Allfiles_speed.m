%% OFT_Trace_Metrics.m
% Open-field video → XY trace, speed, distance, center time, CSV + plots
% Updated for arena dimensions: 11 in × 5 in (27.94 × 12.70 cm)
% + Blue-LED stimulation detection → mean speed during STIM vs NO-STIM

clc; clear; close all;

%% 

vidFile             = 'D91_2022_10_20_1308.mp4';  % path to your video file

% Area of the Feild (11" x 5")

arena_width_cm      = 27.94;            % 11 inches → horizontal side in cm
arena_height_cm     = 12.70;            % 5 inches → vertical side in cm
arena_fills_width   = true;             % true if arena spans the full image width
arena_width_px      = [];               % set if arena does not fill frame


center_frac         = 0.5;              % center box fraction (0.5 = middle 50%)
immobile_speed_cm_s = 0.0;              % immobility threshold (cm/s)
smooth_win          = 5;                % moving average window (frames)
sample_frames_bg    = 300;              % frames used for background median

stim_roi_mode       = 'auto';           % 'auto' (top-left) or 'click' (pick once)
stim_roi_box        = [];               % [x y w h] if you want to hard-code ROI
stim_min_on_sec     = 0.30;             % keep ON blocks >= 300 ms
stim_min_off_sec    = 0.20;             % merge OFF gaps < 200 ms
stim_thresh_sigma   = 4;                % threshold = baseline + N*sigma (robust)
save_epoch_csv      = true;             % save *_stim_epochs.csv next to video

%% 

v = VideoReader(vidFile);
fps = v.FrameRate;
H   = v.Height;
W   = v.Width;

N_est     = max(1, round(v.Duration * fps));
n_samples = min(sample_frames_bg, N_est);
ts        = linspace(0, max(v.Duration - 1e-3, 0), n_samples);
bg_stack  = zeros(H, W, n_samples, 'uint8');

for k = 1:n_samples
    v.CurrentTime = ts(k);
    fr = readFrame(v);
    bg_stack(:,:,k) = rgb2gray(fr);
end
bg = median(bg_stack, 3);

v.CurrentTime = 0;
xy_px = nan(N_est, 2);
frame_idx = 0;

se_close = strel('disk', 4);
se_open  = strel('disk', 2);

while hasFrame(v)
    fr = readFrame(v);
    frame_idx = frame_idx + 1;

    g = rgb2gray(fr);
    d = imabsdiff(g, bg);

    T_otsu = graythresh(d) * 255;
    T      = max(T_otsu, 20);
    bw     = d > T;

    bw = imclose(bw, se_close);
    bw = imopen(bw,  se_open);
    bw = bwareafilt(bw, 1);

    s = regionprops(bw, 'Centroid');
    if ~isempty(s)
        xy_px(frame_idx, :) = s.Centroid;
    end
end

xy_px = xy_px(1:frame_idx, :);
N     = frame_idx;
t     = (0:N-1)' / fps;

xy_px = fillmissing(xy_px, 'linear', 1, 'EndValues','nearest');
if smooth_win > 1
    xy_px = movmean(xy_px, smooth_win, 1);
end

if arena_fills_width
    px_per_cm = W / arena_width_cm;
else
    assert(~isempty(arena_width_px) && arena_width_px > 0, ...
        'Set arena_width_px when arena_fills_width=false.');
    px_per_cm = arena_width_px / arena_width_cm;
end
cm_per_px = 1 / px_per_cm;
xy_cm = xy_px * cm_per_px;

steps_cm = sqrt(sum(diff(xy_cm,1,1).^2, 2));
total_distance_cm = nansum(steps_cm);
speed_cm_s = [0; steps_cm] * fps;
immobile = speed_cm_s < immobile_speed_cm_s;
immobile_pct = 100 * mean(immobile, 'omitnan');

W_cm = arena_width_cm;
H_cm = arena_height_cm;
cx = W_cm/2; cy = H_cm/2;
center_w_cm = center_frac * W_cm;
center_h_cm = center_frac * H_cm;

in_center = xy_cm(:,1) >= (cx - center_w_cm/2) & xy_cm(:,1) <= (cx + center_w_cm/2) & ...
            xy_cm(:,2) >= (cy - center_h_cm/2) & xy_cm(:,2) <= (cy + center_h_cm/2);
center_pct = 100 * mean(in_center, 'omitnan');

%% 

v2  = VideoReader(vidFile);
fps2 = v2.FrameRate;
W2   = v2.Width; H2 = v2.Height;

switch lower(stim_roi_mode)
    case 'auto'
        w = max(40, round(0.08*W2));   % ~8% of width, min 40 px
        h = max(40, round(0.08*H2));   % ~8% of height, min 40 px
        roi = [5 5 min(w,W2-5) min(h,H2-5)];  % [x y w h] at top-left
    case 'click'
        f1 = read(v2,1);
        imshow(f1); title('Drag a rectangle around the blue LED, double-click to finish');
        r = imrect; roi = round(getPosition(r)); close;
    otherwise
        assert(~isempty(stim_roi_box) && numel(stim_roi_box)==4, ...
            'Provide stim_roi_box = [x y w h] or use stim_roi_mode = auto/click');
        roi = round(stim_roi_box);
end

N2 = max(1, round(v2.Duration * fps2));
blue_sig = nan(N2,1);
i = 0;
x = roi(1); y = roi(2); w = roi(3); h = roi(4);
while hasFrame(v2)
    fr = readFrame(v2); i = i + 1;
    sub = fr(max(1,y):min(H2,y+h-1), max(1,x):min(W2,x+w-1), :);
    R = double(sub(:,:,1)); G = double(sub(:,:,2)); B = double(sub(:,:,3));
    blue_sig(i) = mean(B(:)) - 0.5*(mean(R(:))+mean(G(:)));
end
blue_sig = blue_sig(1:i);
t_stim = (0:numel(blue_sig)-1)'/fps2;

n = numel(blue_sig);
[sortedVals,~] = sort(blue_sig);
lowN = max(10, round(0.2*n));
lowBand = sortedVals(1:lowN);
baseline = median(lowBand);
noise = 1.4826*mad(lowBand,1);             

sig_s = movmedian(blue_sig, max(3, round(0.25*fps2)));   % ~250 ms smoothing
Tblue = baseline + stim_thresh_sigma*max(noise, eps);    % threshold
raw_on = sig_s > Tblue;


min_on  = max(1, round(stim_min_on_sec * fps2));
min_off = max(1, round(stim_min_off_sec * fps2));
raw_on = imclose(raw_on, ones(min_off,1));   % close short OFF gaps
stim_flag_full = bwareaopen(raw_on, min_on); % remove short ON


L = min(N, numel(stim_flag_full));
stim_flag = stim_flag_full(1:L);
speed_for_stim = speed_cm_s(1:L);

% % --- Epoch list (optional CSV) ---
% if save_epoch_csv
%     [~, base, ~] = fileparts(vidFile);
%     epcsv = [base '_stim_epochs.csv'];
%     dff = diff([false; stim_flag; false]);
%     starts = find(dff==1);
%     stops  = find(dff==-1)-1;
%     fidE = fopen(epcsv,'w');
%     fprintf(fidE,'start_frame,end_frame,start_s,end_s,duration_s\n');
%     for kk = 1:numel(starts)
%         sF = starts(kk); eF = stops(kk);
%         sT = (sF-1)/fps2; eT = (eF-1)/fps2;
%         fprintf(fidE,'%d,%d,%.6f,%.6f,%.6f\n', sF-1, eF-1, sT, eT, eT-sT);
%     end
%     fclose(fidE);
%     fprintf('Saved stim epochs: %s (n=%d)\n', epcsv, numel(starts));
% end

% --- Speeds during STIM vs NO-STIM ---
mean_speed_stim    = mean(speed_for_stim(stim_flag), 'omitnan');
mean_speed_nostim  = mean(speed_for_stim(~stim_flag), 'omitnan');

%% Plotting

figure('Name','Trace','Color','w');
plot(xy_cm(:,1), xy_cm(:,2), '-', 'LineWidth', 1.5);
axis equal ij; box on;
xlabel('x (cm)'); ylabel('y (cm)');
title(sprintf('Trace (Total distance: %.1f cm)', total_distance_cm));
hold on;
rectangle('Position',[cx-center_w_cm/2, cy-center_h_cm/2, center_w_cm, center_h_cm], ...
          'EdgeColor','k','LineStyle','--');

figure('Name','Speed','Color','w');
plot(t, speed_cm_s, 'LineWidth', 1.2); box on;
yline(immobile_speed_cm_s,'--');
xlabel('Time (s)'); ylabel('Speed (cm/s)');
title(sprintf('Speed | Immobile < %.1f cm/s | Immobile: %.1f%% | Center: %.1f%%', ...
    immobile_speed_cm_s, immobile_pct, center_pct));

figure('Name','Heatmap','Color','w');
nb = 60;
xedges = linspace(min(xy_cm(:,1)), max(xy_cm(:,1)), nb);
yedges = linspace(min(xy_cm(:,2)), max(xy_cm(:,2)), nb);
Hmap = histcounts2(xy_cm(:,1), xy_cm(:,2), xedges, yedges);
imagesc(xedges, yedges, Hmap'); axis ij image;
xlabel('x (cm)'); ylabel('y (cm)'); colorbar;
title('Occupancy heatmap');

figure('Name','Blue stim detection','Color','w');
subplot(2,1,1);
plot(t_stim, blue_sig, 'LineWidth', 1); hold on;
plot(t_stim, sig_s, 'LineWidth', 1.2);
yline(Tblue,'--');
xlabel('Time (s)'); ylabel('Blueness');
legend({'raw','smoothed','threshold'},'Location','best'); box on; title('Blue metric');
subplot(2,1,2);
stairs(t_stim(1:L), double(stim_flag), 'LineWidth', 1.4);
ylim([-0.2 1.2]); box on; xlabel('Time (s)'); ylabel('Stim ON'); title('Detected stimulation');

%% Summary Chart

fprintf('\n--- Open-field metrics ---\n');
fprintf('Frames: %d | FPS: %.3f\n', N, fps);
fprintf('Total distance: %.1f cm\n', total_distance_cm);
fprintf('Mean speed: %.2f cm/s (median: %.2f)\n', mean(speed_cm_s,'omitnan'), median(speed_cm_s,'omitnan'));
fprintf('Immobility: %.1f %% | Center time: %.1f %%\n', immobile_pct, center_pct);
fprintf('Arena size: %.2f × %.2f cm\n', arena_width_cm, arena_height_cm);

fprintf('\n--- STIM vs NO-STIM ---\n');
fprintf('Mean speed during STIM:    %.2f cm/s\n', mean_speed_stim);
fprintf('Mean speed during NO-STIM: %.2f cm/s\n', mean_speed_nostim);
