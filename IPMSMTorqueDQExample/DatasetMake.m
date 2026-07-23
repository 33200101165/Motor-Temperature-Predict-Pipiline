%% IPMSM Torque DQ 批量仿真生成数据集
% 基于IPMSMTorqueDQData.m中的电机参数定义转速/转矩遍历范围，
% 运行IPMSMTorqueDQTrain.slx批量仿真并输出标准化CSV数据集。
%
% 数据集包含两种工况类型：
%   1. 网格稳态：转速[200, 500, 1000, 1500, 1650]rpm × 转矩[0,50,100,205]N·m
%      每个稳态工况运行100s，每1s记录一次数据。
%   2. 随机切换：单段30~100s随机切换转速和转矩
%      每个随机工况运行1000s，每1s记录一次数据。
%
% CSV格式：i_d,i_q,u_q,u_d,motor_speed,torque,ambient,Tstator,Trotor,profile_id
%
% 模型信号映射（Out1~Out9）：
%   Out1: i_d (d轴电流)      Out2: i_q (q轴电流)
%   Out3: u_d (d轴电压)      Out4: u_q (q轴电压)
%   Out5: motor_speed (转速) Out6: torque (转矩)
%   Out7: ambient (环境温度) Out8: Tstator (定子温度)
%   Out9: Trotor (转子温度)
%
% 依赖：
%   - IPMSMTorqueDQTrain.slx（Simulink模型，需包含Out1~Out9输出端口）
%   - IPMSMTorqueDQData.m（电机参数预加载脚本）

clear; clc; close all;

model_name = 'IPMSMTorqueDQTrain';
csv_path = 'ipmsm_torque_dq_dataset.csv';

% ========== 0. 加载电机参数并打开模型 ==========
fprintf('加载电机参数...\n');
IPMSMTorqueDQData;
open_system(model_name);

% 关闭 Simscape 日志和 Scope 日志以加速批量仿真
set_param(model_name, 'SimscapeLogType', 'none');
set_param(model_name, 'SignalLogging', 'off');
set_param(model_name, 'DSMLogging', 'off');

% ========== 1. 仿真与采样参数 ==========
% 网格稳态工况定义
speed_grid  = [10, 200, 500, 800, 1000];  % rpm
torque_grid = [10, 20, 50, 80];                % N·m

% 随机切换工况数量
n_random_profiles = 10;   % 随机切换工况数

% 仿真与采样设置（稳态与随机分开配置）
sim_time_steady  = 100;    % 稳态工况仿真总时长 (s)
sim_time_random  = 1000;   % 随机切换工况仿真总时长 (s)
sample_interval  = 1;      % 数据采样间隔 (s)

% 采样时间网格（均匀间隔，用于插值）
time_grid_steady = (0:sample_interval:sim_time_steady)';   % 列向量
time_grid_random = (0:sample_interval:sim_time_random)';   % 列向量

n_steady = length(speed_grid) * length(torque_grid);
total_profiles = n_steady + n_random_profiles;
fprintf('网格稳态工况数：%d（转速×转矩 = %d×%d），每工况 %ds\n', n_steady, ...
    length(speed_grid), length(torque_grid), sim_time_steady);
fprintf('随机切换工况数：%d，每工况 %ds\n', n_random_profiles, sim_time_random);
fprintf('总工况数：%d\n', total_profiles);
fprintf('稳态工况采样点数：%d（%.0fs ~ %.0fs，间隔%.0fs）\n', ...
    length(time_grid_steady), time_grid_steady(1), time_grid_steady(end), sample_interval);
fprintf('随机工况采样点数：%d（%.0fs ~ %.0fs，间隔%.0fs）\n', ...
    length(time_grid_random), time_grid_random(1), time_grid_random(end), sample_interval);
fprintf('预计数据总行数：%d\n', n_steady * length(time_grid_steady) + ...
    n_random_profiles * length(time_grid_random));

% ========== 2. 定位模型中的关键模块 ==========
% Torque_ref Lookup_n-D 块
blk_torque_ref = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Lookup_n-D', 'Name', 'Torque_ref');
assert(~isempty(blk_torque_ref), '错误: 未找到Torque_ref Lookup_n-D模块');
blk_torque_ref = blk_torque_ref{1};

% Speed_ref Lookup_n-D 块
blk_speed_ref = find_system(model_name, 'SearchDepth', 1, ...
    'BlockType', 'Lookup_n-D', 'Name', 'Speed_ref');
assert(~isempty(blk_speed_ref), '错误: 未找到Speed_ref Lookup_n-D模块');
blk_speed_ref = blk_speed_ref{1};

% 验证必要的Outport存在
outport_blocks = find_system(model_name, 'SearchDepth', 1, 'BlockType', 'Outport');
assert(length(outport_blocks) >= 9, ...
    '错误: 模型需要至少9个Outport模块 (Out1~Out9)，当前找到%d个', length(outport_blocks));
fprintf('模型验证通过：找到%d个Outport模块\n', length(outport_blocks));

% 输出所有 Outport 名称和编号，便于验证信号映射
for i = 1:length(outport_blocks)
    port_name = get_param(outport_blocks{i}, 'Name');
    port_num  = get_param(outport_blocks{i}, 'Port');
    fprintf('  %s -> Port %s\n', port_name, port_num);
end

% ========== 3. 写入CSV表头 ==========
header = 'i_d,i_q,u_q,u_d,motor_speed,torque,ambient,Tstator,Trotor,profile_id';
fid = fopen(csv_path, 'w');
fprintf(fid, '%s\n', header);
fclose(fid);

% ========== 4. 批量仿真 ==========
profile_id = 0;
valid_count = 0;
total_rows_written = 0;
tic;

fprintf('\n========== 开始批量仿真 ==========\n');
fprintf('稳态: %d个工况×%ds + 随机: %d个工况×%ds，请耐心等待...\n', ...
    n_steady, sim_time_steady, n_random_profiles, sim_time_random);

% 禁用仿真过程中的警告回溯，加快批量运行
warning('off', 'backtrace');

%% ---- 4a. 网格稳态工况 ----
fprintf('\n--- 阶段1: 网格稳态工况 (%d个) ---\n', n_steady);

for spd = speed_grid
    for trq = torque_grid
        profile_id = profile_id + 1;

        % 进度显示
        if mod(profile_id, 5) == 0 || profile_id == 1
            elapsed = toc;
            if profile_id > 1
                eta = elapsed / profile_id * (total_profiles - profile_id);
                fprintf('进度: %d/%d (%.1f%%), 已用时%.0fs, 预计剩余%.0fs\n', ...
                    profile_id, total_profiles, ...
                    100*profile_id/total_profiles, elapsed, eta);
            end
        end
        fprintf('  [稳态 %d] 转速=%drpm, 转矩=%dNm ... ', profile_id, spd, trq);

        % 设置恒定的转矩和转速参考值
        % Lookup Table 在 [0, sim_time_steady] 范围内输出恒定值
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
            warning('仿真异常 (spd=%d, trq=%d): %s', spd, trq, ME.message);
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

%% ---- 4b. 随机切换工况 ----
fprintf('\n--- 阶段2: 随机切换工况 (%d个) ---\n', n_random_profiles);
rng(42);  % 固定随机种子以保证可重复性

for r_idx = 1:n_random_profiles
    profile_id = profile_id + 1;

    % 生成随机切换序列
    [t_bp, spd_seq, trq_seq] = make_random_profile(...
        sim_time_random, speed_grid, torque_grid);

    % 进度显示
    elapsed = toc;
    eta = elapsed / profile_id * (total_profiles - profile_id);
    fprintf('进度: %d/%d (%.1f%%), 已用时%.0fs, 预计剩余%.0fs\n', ...
        profile_id, total_profiles, ...
        100*profile_id/total_profiles, elapsed, eta);
    fprintf('  [随机 %d] 共%d段切换 ... ', r_idx, length(t_bp)-1);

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
            'StopTime', num2str(sim_time_random), ...
            'SaveOutput', 'on', ...
            'OutputSaveName', 'yout');
    catch ME
        warning('仿真异常 (随机切换#%d): %s', r_idx, ME.message);
        fprintf('失败\n');
        continue;
    end

    % 提取并写入数据
    [rows, ok] = extract_and_write(out, csv_path, time_grid_random, profile_id);
    if ok
        valid_count = valid_count + 1;
        total_rows_written = total_rows_written + rows;
        fprintf('成功 (%d行)\n', rows);
    else
        fprintf('数据提取失败\n');
    end
end

elapsed_total = toc;

% ========== 5. 最终报告 ==========
fprintf('\n========== 数据集生成完成 ==========\n');
fprintf('CSV路径：%s\n', csv_path);
fprintf('遍历工况总数：%d\n', profile_id);
fprintf('成功仿真工况数：%d\n', valid_count);
fprintf('总写入数据行数：%d\n', total_rows_written);
fprintf('数据有效率：%.1f%%\n', 100*valid_count/max(profile_id,1));
fprintf('总用时：%.1f 秒 (%.1f 分钟, %.1f 小时)\n', ...
    elapsed_total, elapsed_total/60, elapsed_total/3600);
if valid_count > 0
    fprintf('平均每工况：%.1f 秒\n', elapsed_total/valid_count);
end

% ========== 6. 数据验证 ==========
if total_rows_written > 0
    fprintf('\n--- 数据验证 ---\n');
    try
        data_table = readtable(csv_path);
        fprintf('CSV行数：%d\n', height(data_table));
        fprintf('列数：%d\n', width(data_table));
        fprintf('列名：%s\n', strjoin(data_table.Properties.VariableNames, ', '));

        % 统计各工况的数据量
        fprintf('\n各工况数据行数统计：\n');
        profile_counts = groupsummary(data_table, 'profile_id');
        disp(profile_counts);

        fprintf('\n各列基本统计：\n');
        summary(data_table);
    catch ME
        fprintf('数据验证失败：%s\n', ME.message);
    end
end

% 恢复警告
warning('on', 'backtrace');

fprintf('\n脚本执行完毕。\n');

% ========================================================================
%% 辅助函数
% ========================================================================

function [rows, ok] = extract_and_write(out, csv_path, time_grid, profile_id)
% 从仿真输出中提取 Outport 信号，插值到均匀时间网格，并逐行写入 CSV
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

try
    yout = out.yout;

    % 9路信号的插值结果
    interp_data = cell(1, 9);
    sig_labels  = {'i_d','i_q','u_d','u_q','speed','torque','ambient','Tstator','Trotor'};

    for k = 1:9
        % 获取第 k 个信号的 timeseries
        ts = get_ts(yout, k);
        if isempty(ts)
            warning('工况 %d: 信号 %s 为空', profile_id, sig_labels{k});
            return;
        end

        t_vec = ts.Time;
        d_mat = ts.Data;

        if isempty(t_vec) || length(t_vec) < 2
            warning('工况 %d: 信号 %s 时间点不足 (length=%d)', ...
                profile_id, sig_labels{k}, length(t_vec));
            return;
        end

        % ---- 从 Data 矩阵中提取标量列 ----
        % timeseries.Data 可能是 N×1（标量信号）或 N×M（向量信号）
        % 只取第一列作为标量值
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
                warning('工况 %d: 信号 %s 维度异常 (t=%d, d=%d), 截断到%d', ...
                    profile_id, sig_labels{k}, n_t, length(d_vec), n_min);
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

% 解包
i_d_interp     = interp_data{1};
i_q_interp     = interp_data{2};
u_d_interp     = interp_data{3};
u_q_interp     = interp_data{4};
speed_interp   = interp_data{5};
torque_interp  = interp_data{6};
ambient_interp = interp_data{7};
tstator_interp = interp_data{8};
trotor_interp  = interp_data{9};

% ---- 逐行写入 CSV ----
n_samples = length(time_grid);
profile_rows = 0;
field_names = {'i_d','i_q','u_q','u_d','motor_speed','torque', ...
               'ambient','Tstator','Trotor'};

for t_idx = 1:n_samples
    % CSV列顺序: i_d,i_q,u_q,u_d,motor_speed,torque,ambient,Tstator,Trotor,profile_id
    data_row = [i_d_interp(t_idx), i_q_interp(t_idx), ...
                u_q_interp(t_idx), u_d_interp(t_idx), ...
                speed_interp(t_idx), torque_interp(t_idx), ...
                ambient_interp(t_idx), ...
                tstator_interp(t_idx), trotor_interp(t_idx), ...
                profile_id+90];

    % 跳过含NaN的行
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
    elem = yout{idx};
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
% 生成随机切换的转速/转矩时间序列（阶跃变化）
%
% 每段持续时间在 30~100s 之间随机选择，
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
    % 随机段长 30~100s
    seg_dur = 30 + rand() * 70;  % [30, 100] s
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
