%% PMSM热模型批量仿真生成瞬态CSV数据集
% 基于PMSMDriveThermalData.m中的电机参数定义转速遍历范围，
% 运行PMSMDriveThermalTrain.slx批量仿真并输出标准化CSV数据集。
%
% 每次仿真运行2s，在第0.5s时转速阶跃变化，每0.1s采样保存一行瞬态数据。
%
% CSV格式：u_q, u_d, motor_speed, i_d, i_q, pm, torque, profile_id, time
%
% 依赖：
%   - PMSMDriveThermalTrain.slx（Simulink模型，需包含Out1~Out6输出端口）
%   - PMSMDriveThermalData.m（电机参数预加载脚本）

clear; clc; close all;

model_name = 'PMSMDriveThermalTrain';
csv_path = 'pmsm_thermal_train_dataset.csv';

% ========== 0. 加载电机参数并打开模型 ==========
fprintf('加载电机参数...\n');
PMSMDriveThermalData;
open_system(model_name);

% ========== 1. 仿真与采样参数 ==========
% 转速遍历范围 (rpm)
% rpm_nom = 60*fnom/N，额定转速约1000rpm
speed_list = linspace(100,1500,15);

% 仿真与采样设置
sim_time        = 2.0;   % 单次仿真总时长 (s)
sample_interval = 0.05;   % 数据采样间隔 (s)

% 采样时间网格（均匀间隔，用于插值）
time_grid = (0:sample_interval:sim_time)';  % 列向量

total_profiles = length(speed_list);
fprintf('总工况数：%d（仅遍历转速）\n', total_profiles);
fprintf('每工况采样点数：%d（%.1fs ~ %.1fs，间隔%.1fs）\n', ...
    length(time_grid), time_grid(1), time_grid(end), sample_interval);
fprintf('预计数据总行数：%d\n', total_profiles * length(time_grid));

% ========== 2. 定位模型中的关键模块 ==========
% 转速参考 Step 块
blk_step_speed = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Step', 'Name', 'Step');
assert(~isempty(blk_step_speed), '错误: 未找到Step 模块');
blk_step_speed = blk_step_speed{1};

blk_step_speed1 = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Step', 'Name', 'Step1');
assert(~isempty(blk_step_speed1), '错误: 未找到Step1 模块');
blk_step_speed1 = blk_step_speed1{1};
% 验证必要的Outport存在
outport_blocks = find_system(model_name, 'SearchDepth', 1, 'BlockType', 'Outport');
assert(length(outport_blocks) >= 6, ...
    '错误: 模型需要至少6个Outport模块 (Out1~Out6)，当前找到%d个', length(outport_blocks));
fprintf('模型验证通过：找到%d个Outport模块\n', length(outport_blocks));

% ========== 3. 写入CSV表头 ==========
header = 'u_q,u_d,motor_speed,i_d,i_q,pm,torque,ambient,profile_id,time';
fid = fopen(csv_path, 'w');
fprintf(fid, '%s\n', header);
fclose(fid);

% ========== 4. 批量仿真（单层转速循环） ==========
profile_id = 0;
valid_count = 0;
total_rows_written = 0;
tic;

fprintf('\n========== 开始批量仿真 ==========\n');
ambient = 273.15+randi([15,30]);
for spd = speed_list
    ambient = 273.15+randi([15,30]);
    profile_id = profile_id + 1;
    % ---- 进度显示 ----
    if mod(profile_id, 5) == 0 || profile_id == 1
        elapsed = toc;
        eta = elapsed / profile_id * (total_profiles - profile_id);
        fprintf('进度: %d/%d (%.1f%%), 已用时%.0fs, 预计剩余%.0fs\n', ...
            profile_id, total_profiles, ...
            100*profile_id/total_profiles, elapsed, eta);
    end

    % ---- 4a. 设置工况参数 ----
    % 转速参考：Step块在0.5s时从0阶跃到目标转速
    begin= 0;
    step_time=rand(1);
    set_param(blk_step_speed, 'Time', num2str(step_time));
    set_param(blk_step_speed, 'Before', num2str(begin));
    set_param(blk_step_speed, 'After', num2str(spd));

    begin1=0;
    spd1=-spd+spd*rand(1);
    step_time1=(2-step_time)*rand(1)+step_time;
    set_param(blk_step_speed1, 'Time', num2str(step_time1));
    set_param(blk_step_speed1, 'Before', num2str(begin1));
    set_param(blk_step_speed1, 'After', num2str(spd1));
    % ---- 4b. 运行仿真 ----
    try
        out = sim(model_name, ...
            'StopTime', num2str(sim_time), ...
            'SaveOutput', 'on', ...
            'OutputSaveName', 'yout');
    catch ME
        warning('工况 %d 仿真异常 (spd=%.0f): %s', ...
            profile_id, spd, ME.message);
        continue;
    end

    % ---- 4c. 提取原始信号时间序列 ----
    time = out.tout;
    if isempty(time) || length(time) < 10
        warning('工况 %d 时间向量太短', profile_id);
        continue;
    end

    try
        % 提取yout数据：兼容 Dataset / struct / timeseries 三种格式
        yout = out.yout;
        id_raw    = yout(:,1);
        iq_raw    = yout(:,2);
        vd_raw    = yout(:,3);
        vq_raw    = yout(:,4);
        speed_raw  = yout(:,5);
        torque_raw = yout(:,6);
        ambient_raw= yout(:,7);
        pm_raw     = yout(:,8);

    catch ME
        warning('工况 %d 数据提取异常 (spd=%.0f): %s', ...
            profile_id, spd, ME.message);
        continue;
    end

    % ---- 4d. 插值到均匀时间网格 ----
    % 确保数据为列向量或矩阵，使用线性插值
    try
        % 处理重复时间点（取每个唯一时间的最后一条记录）
        [time_unique, idx_unique] = unique(time, 'last');

        i_d_interp  = interp1(time_unique, id_raw(idx_unique), time_grid, 'linear', 'extrap');
        i_q_interp  = interp1(time_unique, iq_raw(idx_unique), time_grid, 'linear', 'extrap');
        u_d_interp  = interp1(time_unique, vd_raw(idx_unique), time_grid, 'linear', 'extrap');
        u_q_interp  = interp1(time_unique, vq_raw(idx_unique), time_grid, 'linear', 'extrap');
        speed_interp = interp1(time_unique, speed_raw(idx_unique), time_grid, 'linear', 'extrap');
        torque_interp = interp1(time_unique, torque_raw(idx_unique), time_grid, 'linear', 'extrap');
        ambient_interp = interp1(time_unique, ambient_raw(idx_unique), time_grid, 'linear', 'extrap');
        pm_interp    = interp1(time_unique, pm_raw(idx_unique), time_grid, 'linear', 'extrap');
    catch ME
        warning('工况 %d 插值异常 (spd=%.0f): %s', ...
            profile_id, spd, ME.message);
        continue;
    end

    % ---- 4e. 逐行写入CSV ----
    n_samples = length(time_grid);
    profile_rows = 0;
    for t_idx = 1:n_samples
        data_row = [u_q_interp(t_idx), u_d_interp(t_idx), speed_interp(t_idx), ...
                    i_d_interp(t_idx), i_q_interp(t_idx), pm_interp(t_idx), ...
                    torque_interp(t_idx), ambient_interp(t_idx),profile_id+15, time_grid(t_idx)];

        % 跳过含NaN的行
        nan_mask = isnan(data_row(1:end-2));  % 不检查profile_id和time
        if any(nan_mask)
            field_names = {'u_q','u_d','motor_speed','i_d','i_q','pm','torque','ambient'};
            missing = field_names(nan_mask);
            warning('工况 %d, t=%.2fs 缺失信号: %s，跳过写入', ...
                profile_id, time_grid(t_idx), strjoin(missing, ', '));
            continue;
        end

        writematrix(data_row, csv_path, ...
            'WriteMode', 'append', 'Delimiter', ',');
        profile_rows = profile_rows + 1;
    end

    valid_count = valid_count + 1;
    total_rows_written = total_rows_written + profile_rows;

end

elapsed_total = toc;

% ========== 5. 最终报告 ==========
fprintf('\n========== 数据集生成完成 ==========\n');
fprintf('CSV路径：%s\n', csv_path);
fprintf('遍历工况总数：%d\n', profile_id);
fprintf('成功仿真工况数：%d\n', valid_count);
fprintf('总写入数据行数：%d\n', total_rows_written);
fprintf('数据有效率：%.1f%%\n', 100*valid_count/profile_id);
fprintf('总用时：%.1f 秒 (%.1f 分钟)\n', elapsed_total, elapsed_total/60);
if valid_count > 0
    fprintf('平均每工况：%.2f 秒\n', elapsed_total/valid_count);
end

% ========== 6. 数据验证 ==========
if total_rows_written > 0
    fprintf('\n--- 数据验证 ---\n');
    try
        data_table = readtable(csv_path);
        fprintf('CSV行数：%d\n', height(data_table));
        fprintf('列数：%d\n', width(data_table));
        fprintf('列名：%s\n', strjoin(data_table.Properties.VariableNames, ', '));
        fprintf('\n各列统计：\n');
        summary(data_table);
    catch ME
        fprintf('数据验证失败：%s\n', ME.message);
    end
end

fprintf('\n脚本执行完毕。\n');
