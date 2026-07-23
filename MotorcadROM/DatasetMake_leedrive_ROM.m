%% leedrive_train_ROM 批量仿真生成数据集
% 基于 leedrive_train_ROM.slx 模型，遍历转速/转矩网格运行批量仿真，
% 并输出标准化 CSV 数据集。
%
% 数据集包含两种工况类型：
%   1. 网格稳态：转矩 [10,40,70,100] N·m × 转速 [-2000,1000,4000,7000,10000] rpm
%      每个稳态工况运行 10000s，每 5s 记录一次数据。
%   2. 随机阶跃切换：在稳态工作点之间随机阶跃跳变，每 300~1000s 切换一次
%      每个动态工况运行 50000s，每 5s 记录一次数据。
%
% 常量模块参数每5个工况轮换一次：
%   InletTemp_degC : [20:1:30] (11档)
%   Flowrate_lpm   : [1:1:5]   (5档)
%   （ROM2 无 DCBusVoltage 模块；Ventilated 参数与 HWJ 保持一致）
%
% 模型信号映射（Outport）：
%   Out1 (Port1): yoke_temp       Out2 (Port2): magnet_temp
%   Out3 (Port3): winding_temp    Out5 (Port4): tooth_temp
%   Out4 (Port5): TorqueRef_Nm    Out6 (Port6): SpeedRef_RPM
%   Out7 (Port7): HWJ_Flowrate    Out8 (Port8): HWJ_InletTemp
%   Out9 (Port9): Vent_Flowrate   Out10(Port10):Vent_InletTemp
%
% 依赖：
%   - leedrive_train_ROM2.slx（Simulink 模型）

clear; clc; close all;

model_name = 'leedrive_train_ROM';
csv_path   = 'leedrive_train_ROM_dataset.csv';

% ========== 0. 打开模型并配置加速 ==========
fprintf('打开模型 %s ...\n', model_name);
open_system(model_name);

% 关闭 Simscape 日志和 Scope 日志以加速批量仿真
% set_param(model_name, 'SimscapeLogType', 'none');
set_param(model_name, 'SignalLogging', 'off');
set_param(model_name, 'DSMLogging', 'off');

% ========== 1. 仿真与采样参数 ==========
% 网格稳态工况定义
torque_grid = linspace(-80, 80, 4);          % [50, 66.67, 83.33, 100] N·m
speed_grid  = linspace(0, 8000, 5);       % [1000, 2750, 4500, 6250, 8000] rpm

n_steady  = length(torque_grid) * length(speed_grid);  % 4×5 = 20
n_dynamic = 10;                              % 动态随机阶跃工况数
total_profiles = n_steady + n_dynamic;       % 30

% 仿真与采样设置
sim_time_steady  = 10000;    % 稳态工况仿真总时长 (s)
sim_time_dynamic = 50000;    % 动态工况仿真总时长 (s)
sample_interval  = 5;        % 数据采样间隔 (s)

% 采样时间网格（均匀间隔，用于插值）
time_grid_steady  = (0:sample_interval:sim_time_steady)';   % 列向量
time_grid_dynamic = (0:sample_interval:sim_time_dynamic)';  % 列向量

fprintf('========================================\n');
fprintf('数据集生成参数 (leedrive_train_ROM2):\n');
fprintf('  转矩网格: [%s] N·m (%d点)\n', num2str(torque_grid), length(torque_grid));
fprintf('  转速网格: [%s] rpm (%d点)\n', num2str(speed_grid), length(speed_grid));
fprintf('  网格稳态工况数: %d (每工况 %ds)\n', n_steady, sim_time_steady);
fprintf('  动态随机工况数: %d (每工况 %ds)\n', n_dynamic, sim_time_dynamic);
fprintf('  总工况数: %d\n', total_profiles);
fprintf('  采样间隔: %ds\n', sample_interval);
fprintf('  稳态单工况采样点: %d\n', length(time_grid_steady));
fprintf('  动态单工况采样点: %d\n', length(time_grid_dynamic));
fprintf('  预计数据总行数: %d\n', ...
    n_steady * length(time_grid_steady) + n_dynamic * length(time_grid_dynamic));
fprintf('========================================\n');

% ========== 2. 常量模块参数数组 ==========
% 每5个工况轮换一次，各数组独立循环
% 注：ROM2 无 DCBusVoltage 模块，Ventilated 参数与 HWJ 保持一致
InletTemp_arr  = 20:1:30;     % [20,21,22,23,24,25,26,27,28,29,30] degC
Flowrate_arr   = 1:1:5;       % [1,2,3,4,5] lpm

% ========== 3. 定位模型中的关键模块 ==========
fprintf('\n定位模型关键模块...\n');

% TorqueRef_Nm Lookup_n-D 块
blk_torque_ref = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Lookup_n-D', 'Name', 'TorqueRef_Nm');
assert(~isempty(blk_torque_ref), '错误: 未找到 TorqueRef_Nm Lookup_n-D 模块');
blk_torque_ref = blk_torque_ref{1};
fprintf('  找到: TorqueRef_Nm (Lookup_n-D)\n');

% SpeedRef_RPM Lookup_n-D 块
blk_speed_ref = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Lookup_n-D', 'Name', 'SpeedRef_RPM');
assert(~isempty(blk_speed_ref), '错误: 未找到 SpeedRef_RPM Lookup_n-D 模块');
blk_speed_ref = blk_speed_ref{1};
fprintf('  找到: SpeedRef_RPM (Lookup_n-D)\n');

% Constant 模块 — ROM2 有4个 Constant（无 DCBusVoltage）
blk_HWJ_Flowrate = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Constant', 'Name', 'HousingWaterJacket_Flowrate_lpm');
assert(~isempty(blk_HWJ_Flowrate), '错误: 未找到 HousingWaterJacket_Flowrate_lpm Constant 模块');
blk_HWJ_Flowrate = blk_HWJ_Flowrate{1};

blk_HWJ_InletTemp = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Constant', 'Name', 'HousingWaterJacket_InletTemp_degC');
assert(~isempty(blk_HWJ_InletTemp), '错误: 未找到 HousingWaterJacket_InletTemp_degC Constant 模块');
blk_HWJ_InletTemp = blk_HWJ_InletTemp{1};

blk_Vent_Flowrate = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Constant', 'Name', 'Ventilated_Flowrate_lpm');
assert(~isempty(blk_Vent_Flowrate), '错误: 未找到 Ventilated_Flowrate_lpm Constant 模块');
blk_Vent_Flowrate = blk_Vent_Flowrate{1};

blk_Vent_InletTemp = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Constant', 'Name', 'Ventilated_InletTemp_degC');
assert(~isempty(blk_Vent_InletTemp), '错误: 未找到 Ventilated_InletTemp_degC Constant 模块');
blk_Vent_InletTemp = blk_Vent_InletTemp{1};

fprintf('  找到全部 Constant 模块: HWJ_Flowrate, HWJ_InletTemp, Vent_Flowrate, Vent_InletTemp\n');

% 验证 Outport 存在
outport_blocks = find_system(model_name, 'SearchDepth', 1, 'BlockType', 'Outport');
fprintf('  找到 %d 个 Outport 模块\n', length(outport_blocks));
for i = 1:length(outport_blocks)
    port_name = get_param(outport_blocks{i}, 'Name');
    port_num  = get_param(outport_blocks{i}, 'Port');
    fprintf('    %s -> Port %s\n', port_name, port_num);
end

% ========== 4. 写入 CSV 表头 ==========
% ROM2 输出信号: 4路温度(yoke/magnet/winding/tooth) + Torque + Speed
%                + HWJ_Flowrate + HWJ_InletTemp + Vent_Flowrate + Vent_InletTemp
%                共10路 + profile_id
header = ['yoke_temp,magnet_temp,winding_temp,tooth_temp,' ...
          'torque,speed,HWJ_flowrate_lpm,HWJ_inletTemp_degC,' ...
          'Vent_flowrate_lpm,Vent_inletTemp_degC,profile_id'];
fid = fopen(csv_path, 'w');
fprintf(fid, '%s\n', header);
fclose(fid);

% ========== 5. 批量仿真 ==========
profile_id = 0;
valid_count = 0;
total_rows_written = 0;
tic;

fprintf('\n========== 开始批量仿真 ==========\n');
fprintf('稳态: %d个工况 × %ds + 动态: %d个工况 × %ds\n', ...
    n_steady, sim_time_steady, n_dynamic, sim_time_dynamic);
fprintf('请耐心等待...\n\n');

% 禁用仿真过程中的警告回溯，加快批量运行
warning('off', 'backtrace');

%% ---- 5a. 网格稳态工况 ----
fprintf('--- 阶段1: 网格稳态工况 (%d个) ---\n', n_steady);

for trq = torque_grid
    for spd = speed_grid
        profile_id = profile_id + 1;

        % 进度显示
        if mod(profile_id, 5) == 0 || profile_id == 1
            elapsed = toc;
            if profile_id > 1
                eta = elapsed / profile_id * (total_profiles - profile_id);
                fprintf('进度: %d/%d (%.1f%%), 已用时 %.0fs, 预计剩余 %.0fs\n', ...
                    profile_id, total_profiles, ...
                    100*profile_id/total_profiles, elapsed, eta);
            end
        end
        fprintf('  [稳态 %2d] 转矩=%.0f Nm, 转速=%.0f rpm ... ', profile_id, trq, spd);

        % 设置当前工况的常量参数（每5个工况轮换）
        set_constants(profile_id, InletTemp_arr, Flowrate_arr, ...
            blk_HWJ_InletTemp, blk_HWJ_Flowrate, blk_Vent_InletTemp, ...
            blk_Vent_Flowrate);

        % 设置恒定的转矩和转速参考值
        bp_expr   = sprintf('[0 %g]', sim_time_steady);
        trq_table = sprintf('[%g %g]', trq, trq);
        spd_table = sprintf('[%g %g]', spd, spd);

        set_param(blk_torque_ref, 'BreakpointsForDimension1', bp_expr);
        set_param(blk_torque_ref, 'Table', trq_table);
        set_param(blk_speed_ref, 'BreakpointsForDimension1', bp_expr);
        set_param(blk_speed_ref, 'Table', spd_table);

        % 运行仿真
        try
            out = sim(model_name, ...
                'StopTime', num2str(sim_time_steady), ...
                'SaveOutput', 'on', ...
                'OutputSaveName', 'yout');
        catch ME
            warning('仿真异常 (转矩=%.0f, 转速=%.0f): %s', trq, spd, ME.message);
            fprintf('失败\n');
            continue;
        end

        % 提取并写入数据
        [rows, ok] = extract_and_write(out, csv_path, time_grid_steady, profile_id);
        if ok
            valid_count = valid_count + 1;
            total_rows_written = total_rows_written + rows;
            fprintf('成功 (%d行)\n', rows);
        else
            fprintf('数据提取失败\n');
        end
    end
end

%% ---- 5b. 动态随机阶跃工况 ----
fprintf('\n--- 阶段2: 动态随机阶跃工况 (%d个) ---\n', n_dynamic);
rng(42);  % 固定随机种子以保证可重复性

for d_idx = 1:n_dynamic
    profile_id = profile_id + 1;

    % 设置当前工况的常量参数（每5个工况轮换）
    set_constants(profile_id, InletTemp_arr, Flowrate_arr, ...
        blk_HWJ_InletTemp, blk_HWJ_Flowrate, blk_Vent_InletTemp, ...
        blk_Vent_Flowrate);

    % 生成随机阶跃切换序列
    [t_bp, spd_seq, trq_seq] = make_random_profile(...
        sim_time_dynamic, speed_grid, torque_grid);

    % 进度显示
    elapsed = toc;
    eta = elapsed / profile_id * (total_profiles - profile_id);
    fprintf('进度: %d/%d (%.1f%%), 已用时 %.0fs, 预计剩余 %.0fs\n', ...
        profile_id, total_profiles, ...
        100*profile_id/total_profiles, elapsed, eta);
    fprintf('  [动态 %2d] 共 %d 段阶跃切换 ... ', d_idx, length(t_bp)-1);

    % 将切换序列转换为 set_param 所需的字符串
    bp_expr   = mat2str(t_bp);
    spd_table = mat2str(spd_seq);
    trq_table = mat2str(trq_seq);

    set_param(blk_torque_ref, 'BreakpointsForDimension1', bp_expr);
    set_param(blk_torque_ref, 'Table', trq_table);
    set_param(blk_speed_ref, 'BreakpointsForDimension1', bp_expr);
    set_param(blk_speed_ref, 'Table', spd_table);

    % 运行仿真
    try
        out = sim(model_name, ...
            'StopTime', num2str(sim_time_dynamic), ...
            'SaveOutput', 'on', ...
            'OutputSaveName', 'yout');
    catch ME
        warning('仿真异常 (动态工况 #%d): %s', d_idx, ME.message);
        fprintf('失败\n');
        continue;
    end

    % 提取并写入数据
    [rows, ok] = extract_and_write(out, csv_path, time_grid_dynamic, profile_id);
    if ok
        valid_count = valid_count + 1;
        total_rows_written = total_rows_written + rows;
        fprintf('成功 (%d行)\n', rows);
    else
        fprintf('数据提取失败\n');
    end
end

elapsed_total = toc;

% ========== 6. 最终报告 ==========
fprintf('\n========== 数据集生成完成 ==========\n');
fprintf('CSV 路径: %s\n', csv_path);
fprintf('遍历工况总数: %d\n', profile_id);
fprintf('成功仿真工况数: %d\n', valid_count);
fprintf('总写入数据行数: %d\n', total_rows_written);
fprintf('数据有效率: %.1f%%\n', 100*valid_count/max(profile_id,1));
fprintf('总用时: %.1f 秒 (%.1f 分钟, %.1f 小时)\n', ...
    elapsed_total, elapsed_total/60, elapsed_total/3600);
if valid_count > 0
    fprintf('平均每工况: %.1f 秒\n', elapsed_total/valid_count);
end

% 常量参数使用情况汇总
fprintf('\n--- 常量参数使用情况 ---\n');
for p = 1:total_profiles
    idx = floor((p-1)/5);
    iT = mod(idx, length(InletTemp_arr)) + 1;
    fR = mod(idx, length(Flowrate_arr)) + 1;
    fprintf('  Profile %2d: InletTemp=%2d°C, Flowrate=%d lpm\n', ...
        p, InletTemp_arr(iT), Flowrate_arr(fR));
end

% ========== 7. 数据验证 ==========
if total_rows_written > 0
    fprintf('\n--- 数据验证 ---\n');
    try
        data_table = readtable(csv_path);
        fprintf('CSV 行数: %d\n', height(data_table));
        fprintf('列数: %d\n', width(data_table));
        fprintf('列名: %s\n', strjoin(data_table.Properties.VariableNames, ', '));

        % 统计各工况的数据量
        fprintf('\n各工况数据行数统计:\n');
        profile_counts = groupsummary(data_table, 'profile_id');
        disp(profile_counts);

        fprintf('\n各列基本统计:\n');
        summary(data_table);
    catch ME
        fprintf('数据验证失败: %s\n', ME.message);
    end
end

% 恢复警告
warning('on', 'backtrace');

fprintf('\n脚本执行完毕。\n');

% ========================================================================
%% 辅助函数
% ========================================================================

function set_constants(profile_id, InletTemp_arr, Flowrate_arr, ...
    blk_HWJ_InletTemp, blk_HWJ_Flowrate, blk_Vent_InletTemp, blk_Vent_Flowrate)
% 根据当前 profile_id 设置 Constant 模块的值
% 每5个工况轮换一次，各数组独立循环
% 注：ROM2 无 DCBusVoltage；Ventilated 参数与 HWJ 保持一致

    idx = floor((profile_id - 1) / 5);  % 0-based 组索引

    iT = mod(idx, length(InletTemp_arr)) + 1;
    fR = mod(idx, length(Flowrate_arr)) + 1;

    inlet_temp_val = InletTemp_arr(iT);
    flowrate_val   = Flowrate_arr(fR);

    % 设置 Housing Water Jacket 参数
    set_param(blk_HWJ_InletTemp, 'Value', num2str(inlet_temp_val));
    set_param(blk_HWJ_Flowrate,  'Value', num2str(flowrate_val));

    % 设置 Ventilated 参数（与 HWJ 保持一致）
    set_param(blk_Vent_InletTemp, 'Value', num2str(inlet_temp_val));
    set_param(blk_Vent_Flowrate,  'Value', num2str(flowrate_val*1.5));
end

% ------------------------------------------------------------------------

function [rows, ok] = extract_and_write(out, csv_path, time_grid, profile_id)
% 从仿真输出中提取 Outport 信号，插值到均匀时间网格，并逐行写入 CSV
%
% ROM2 输出 10 路信号 (Port1~10):
%   Port1: yoke_temp      Port2: magnet_temp
%   Port3: winding_temp   Port4: tooth_temp
%   Port5: TorqueRef_Nm   Port6: SpeedRef_RPM
%   Port7: HWJ_Flowrate   Port8: HWJ_InletTemp
%   Port9: Vent_Flowrate  Port10: Vent_InletTemp
%
% 每个 Outport 的 timeseries 独立提取其自身的 Time 和 Data，
% 用各自的时间向量做插值，从根本上避免时间/数据长度不匹配。
%
% 输入:
%   out         - sim() 返回的仿真输出结构体
%   csv_path    - CSV 文件路径
%   time_grid   - 均匀采样时间网格 (列向量)
%   profile_id  - 工况序号
%
% 输出:
%   rows        - 写入的数据行数
%   ok          - 是否成功 (logical)

    rows = 0;
    ok   = false;
    n_signals = 10;  % ROM2: Out1~Out10 共10路信号

    try
        yout = out.yout;

        % 各路信号的插值结果
        interp_data = cell(1, n_signals);
        sig_labels  = {'Out1','Out2','Out3','Out5','Out4','Out6', ...
                       'Out7','Out8','Out9','Out10'};

        for k = 1:n_signals
            % 获取第 k 个信号的 timeseries (按 Port 序号)
            ts = get_ts(yout, k);
            if isempty(ts)
                warning('工况 %d: 信号 %s (Port%d) 为空', profile_id, sig_labels{k}, k);
                return;
            end

            t_vec = ts.Time;
            d_mat = ts.Data;

            if isempty(t_vec)
                warning('工况 %d: 信号 %s (Port%d) 时间向量为空', profile_id, sig_labels{k}, k);
                return;
            end

            % 单时间点信号（常见于 Constant 模块输出，如 Flowrate、InletTemp 等）：
            % 提取标量值并复制到整个时间网格，无需插值
            if length(t_vec) == 1
                d_val = double(d_mat(1));
                interp_data{k} = repmat(d_val, size(time_grid));
                continue;
            end

            % ---- 从 Data 矩阵中提取标量列 ----
            n_t = length(t_vec);
            if size(d_mat, 1) == n_t
                d_vec = double(d_mat(:, 1));        % N×M → 取第一列
            elseif size(d_mat, 2) == n_t
                d_vec = double(d_mat(1, :)');       % M×N → 取第一行并转置
            elseif isscalar(d_mat)
                d_vec = repmat(double(d_mat), n_t, 1);  % 标量展开
            else
                d_vec = double(d_mat(:));
                if length(d_vec) ~= n_t
                    n_min = min(n_t, length(d_vec));
                    warning('工况 %d: 信号 %s (Port%d) 维度异常 (t=%d, d=%d), 截断到%d', ...
                        profile_id, sig_labels{k}, k, n_t, length(d_vec), n_min);
                    d_vec = d_vec(1:n_min);
                    t_vec = t_vec(1:n_min);
                end
            end

            % ---- 处理重复时间点 ----
            [t_uniq, idx_u] = unique(t_vec, 'last');

            % ---- 插值到均匀时间网格 ----
            interp_data{k} = interp1(t_uniq, d_vec(idx_u), time_grid, ...
                'linear', 'extrap');
        end

    catch ME
        warning('工况 %d: 数据提取/插值异常: %s', profile_id, ME.message);
        return;
    end

    % 解包 (按 Port 序号: 1=yoke, 2=magnet, 3=winding, 4=tooth,
    %                    5=torque, 6=speed, 7=HWJ_flow, 8=HWJ_inlet,
    %                    9=Vent_flow, 10=Vent_inlet)
    yoke_temp     = interp_data{1};   % Port1: Out1 - yoke温度
    magnet_temp   = interp_data{2};   % Port2: Out2 - magnet温度
    winding_temp  = interp_data{3};   % Port3: Out3 - winding温度
    tooth_temp    = interp_data{4};   % Port4: Out5 - tooth温度
    torque        = interp_data{5};   % Port5: Out4 - TorqueRef_Nm
    speed         = interp_data{6};   % Port6: Out6 - SpeedRef_RPM
    hwj_flow      = interp_data{7};   % Port7: Out7 - HWJ_Flowrate_lpm
    hwj_inlet     = interp_data{8};   % Port8: Out8 - HWJ_InletTemp_degC
    vent_flow     = interp_data{9};   % Port9: Out9 - Vent_Flowrate_lpm
    vent_inlet    = interp_data{10};  % Port10: Out10 - Vent_InletTemp_degC

    % ---- 逐行写入 CSV ----
    n_samples = length(time_grid);
    profile_rows = 0;
    field_names = {'yoke_temp','magnet_temp','winding_temp','tooth_temp', ...
                   'torque','speed','HWJ_flowrate_lpm','HWJ_inletTemp_degC', ...
                   'Vent_flowrate_lpm','Vent_inletTemp_degC'};

    for t_idx = 1:n_samples
        % CSV列顺序: yoke_temp, magnet_temp, winding_temp, tooth_temp,
        %            torque, speed, HWJ_flowrate_lpm, HWJ_inletTemp_degC,
        %            Vent_flowrate_lpm, Vent_inletTemp_degC, profile_id
        data_row = [yoke_temp(t_idx), magnet_temp(t_idx), ...
                    winding_temp(t_idx), tooth_temp(t_idx), ...
                    torque(t_idx), speed(t_idx), ...
                    hwj_flow(t_idx), hwj_inlet(t_idx), ...
                    vent_flow(t_idx), vent_inlet(t_idx), ...
                    profile_id+60];

        % 跳过含 NaN 的行
        nan_mask = isnan(data_row(1:end-1));
        if any(nan_mask)
            missing = field_names(nan_mask);
            warning('工况 %d, t=%.0fs 缺失信号: %s，跳过写入', ...
                profile_id, time_grid(t_idx), strjoin(missing, ', '));
            continue;
        end

        writematrix(data_row, csv_path, 'WriteMode', 'append', 'Delimiter', ',');
        profile_rows = profile_rows + 1;
    end

    rows = profile_rows;
    ok   = true;
end

% ------------------------------------------------------------------------

function ts = get_ts(yout, idx)
% 从 yout 中获取第 idx 个信号的 timeseries 对象
%
% 兼容:
%   - Simulink.SimulationData.Dataset → yout{idx}.Values (timeseries)
%   - struct 数组 → 构造临时 timeseries
%   - 数值矩阵 → 构造临时 timeseries

    if isa(yout, 'Simulink.SimulationData.Dataset')
        try
            elem = yout{idx};
        catch
            ts = [];
            return;
        end
        if isa(elem.Values, 'timeseries')
            ts = elem.Values;
        elseif isa(elem.Values, 'timetable')
            % timetable → 转为 timeseries
            ts = timeseries(elem.Values.Variables, ...
                seconds(elem.Values.Properties.RowTimes - elem.Values.Properties.RowTimes(1)));
        elseif isnumeric(elem.Values)
            ts = timeseries(elem.Values(:), (0:length(elem.Values(:))-1)');
        else
            ts = [];
        end

    elseif isstruct(yout) && isfield(yout, 'signals') && isfield(yout, 'time')
        ts = timeseries(yout.signals(idx).values(:), yout.time(:));

    elseif isnumeric(yout)
        ts = timeseries(yout(:, idx), (0:size(yout, 1)-1)');

    else
        ts = [];
    end
end

% ------------------------------------------------------------------------

function [t_bp, spd_seq, trq_seq] = make_random_profile(sim_time, speed_grid, torque_grid)
% 生成随机阶跃切换的转速/转矩时间序列
%
% 每段持续时间在 300~1000s 之间随机选择，
% 转速和转矩从给定的网格值中随机选取。
%
% 断点格式：[t0, t1, t1+eps, t2, t2+eps, ..., tN]
% 数值格式：[v1, v1, v2,    v2, v3,    ..., vN]
% 通过微小时间间隔 (eps) 实现阶跃跳变，保证 Lookup Table
% 的断点和数值数组长度始终相同。
%
% 输入:
%   sim_time    - 总仿真时间 (s)
%   speed_grid  - 备选转速列表 (rpm)
%   torque_grid - 备选转矩列表 (N·m)
%
% 输出:
%   t_bp    - 切换时间点 (breakpoints)
%   spd_seq - 各断点对应的转速值 (与 t_bp 等长)
%   trq_seq - 各断点对应的转矩值 (与 t_bp 等长)

    t_bp    = zeros(1, 0);  % 空行向量
    spd_seq = zeros(1, 0);
    trq_seq = zeros(1, 0);

    t_current = 0;  % 当前累计时间

    while t_current < sim_time
        % 随机段长 300~1000s
        seg_dur = 300 + rand() * 700;  % [300, 1000] s
        t_next  = min(t_current + seg_dur, sim_time);

        % 随机选择本段的转速和转矩
        v_spd = speed_grid(randi(length(speed_grid)));
        v_trq = torque_grid(randi(length(torque_grid)));

        if isempty(t_bp)
            % 第一个断点：t=0 处直接设置初值
            t_bp(end+1)    = t_current;  %#ok<AGROW>
            spd_seq(end+1) = v_spd;      %#ok<AGROW>
            trq_seq(end+1) = v_trq;      %#ok<AGROW>
        else
            % 在上一段结束时刻 + eps 处插入跳变沿
            t_bp(end+1)    = t_current + 1e-9;  %#ok<AGROW>
            spd_seq(end+1) = v_spd;             %#ok<AGROW>
            trq_seq(end+1) = v_trq;             %#ok<AGROW>
        end

        % 本段结束时刻（保持相同的值，形成平台）
        t_bp(end+1)    = t_next;  %#ok<AGROW>
        spd_seq(end+1) = v_spd;   %#ok<AGROW>
        trq_seq(end+1) = v_trq;   %#ok<AGROW>

        t_current = t_next;
    end

    % 确保至少有2个断点（极小概率回退）
    if length(t_bp) < 2
        t_bp    = [0, sim_time];
        spd_seq = [speed_grid(1), speed_grid(1)];
        trq_seq = [torque_grid(1), torque_grid(1)];
    end
end
