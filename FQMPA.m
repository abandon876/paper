function [Top_predator_fit, Top_predator_pos, Convergence_curve] = FQMPA(SearchAgents_no, Max_iter, lb, ub, dim, fobj)

% ========== 1. 初始化 ==========
Top_predator_pos = zeros(1, dim);
Top_predator_fit = inf;
Convergence_curve = zeros(1, Max_iter);

Prey = initialization(SearchAgents_no, dim, ub, lb);
fitness = inf(SearchAgents_no, 1);

% 边界处理 + 初始评估
for i = 1:SearchAgents_no
    Prey(i, :) = max(min(Prey(i, :), ub), lb);
    fitness(i) = fobj(Prey(i, :));
    if fitness(i) < Top_predator_fit
        Top_predator_fit = fitness(i);
        Top_predator_pos = Prey(i, :);
    end
end

Xmin = repmat(lb, SearchAgents_no, 1);
Xmax = repmat(ub, SearchAgents_no, 1);
FADs = 0.2;
P = 0.5;

% 模糊规则和Q表初始化
rules = [1,1,10,5,1; 2,1,5,10,5; 3,1,1,5,10; 1,2,10,1,1; 2,2,5,10,5; ...
         3,2,1,5,10; 1,3,10,1,1; 2,3,1,5,10; 3,3,1,1,10];
Q_table = init_Q_table(rules);
selected_action = 1;
gamma = 0.9;% 折扣率
prev_D = 1; prev_I = 1; prev_action = 1; prev_reward = 1;

diversity_arr = zeros(1, 50);
eps_val = 1e-8;
elite_ratio = 0.5;% 精英比例
elite_num = round(SearchAgents_no * elite_ratio);

% ========== 2. 主循环 ==========
for Iter = 1:Max_iter
    % 保存上一代
    Prey_old = Prey;
    fitness_old = fitness;
    
    % 计算公共量
    CF = (1 - Iter/Max_iter)^(2*Iter/Max_iter);
    RL = 0.05 * levy(SearchAgents_no, dim, 1.5);
    RB = randn(SearchAgents_no, dim);
    Elite = repmat(Top_predator_pos, SearchAgents_no, 1);
    
    % ---------- 2.1 向量化 MPA 三阶段更新 ----------
    if Iter < Max_iter/3
        stepsize = Elite - RB .* Prey;
        Prey_cand = Prey + P * rand(SearchAgents_no, dim) .* RB .* stepsize;
    elseif Iter < 2*Max_iter/3
        mid = floor(SearchAgents_no/2);
        stepsize = zeros(SearchAgents_no, dim);
        Prey_cand = Prey;
        % 前一半
        stepsize(1:mid, :) = Elite(1:mid, :) - RL(1:mid, :) .* Prey(1:mid, :);
        Prey_cand(1:mid, :) = Prey(1:mid, :) + P * rand(mid, dim) .* RL(1:mid, :) .* stepsize(1:mid, :);
        % 后一半
        stepsize(mid+1:end, :) = RB(mid+1:end, :) .* Elite(mid+1:end, :) - Prey(mid+1:end, :);
        Prey_cand(mid+1:end, :) = Elite(mid+1:end, :) + P * CF * RB(mid+1:end, :) .* stepsize(mid+1:end, :);
    else
        stepsize = RL .* Elite - Prey;
        Prey_cand = Elite + P * CF * RL .* stepsize;
    end
    Prey_cand = max(min(Prey_cand, ub), lb);   % 边界裁剪

    Prey_cand1 = Prey_cand;
    

    
    % ---------- 2.5 Q-learning 奖励与Q表更新（迭代后期启用） ----------
    if Iter > 50
        % 计算种群多样性（使用原函数，可考虑加速但非主要瓶颈）
        [diversity, ~] = crowdingWeightedDiversity(Prey);
        diversity_arr(mod(Iter-1, 50)+1) = diversity;
        div_mean = mean(diversity_arr);
        div_std = std(diversity_arr);
        if div_std == 0
            norm_d = 0;
        else
            norm_d = (diversity - (div_mean - 3*div_std)) / (6*div_std);
            norm_d = max(0, min(1, norm_d));
        end
        D = calc_d_membership(norm_d);
        I = calc_i_membership(Iter, Max_iter);
        
        [action_prob, ~, ~] = fuzzy_defuzzification(D, I, rules);
        % 轮盘赌选动作
        r = rand();
        if r < action_prob(1)
            selected_action = 1; 
        elseif r < action_prob(1)+action_prob(2)
            selected_action = 2; 
        else
            selected_action = 3; 
        end
        for i = 1:SearchAgents_no
            % 随机选择两个不同个体（可预先用 randperm 生成全部对）
            r1 = randi(SearchAgents_no); while r1 == i, r1 = randi(SearchAgents_no); end
            r2 = randi(SearchAgents_no); while r2 == i || r2 == r1, r2 = randi(SearchAgents_no); end
            switch selected_action
                case 1  % 探索
                    Prey_cand1(i,:) = Prey(i,:) + (1-P) * (Prey(r1,:) - Prey(r2,:));
                case 2  % 平衡
                    Prey_cand1(i,:) = Prey(i,:) + (1-P)*(Elite(i,:)-Prey(i,:)) + (1-P)*(Prey(r1,:)-Prey(r2,:));
                case 3  % 开发
                    Prey_cand1(i,:) = Elite(i,:) + CF * (1-P) * (Prey(r1,:)-Prey(r2,:));
            end
        end
        Prey_cand1 = max(min(Prey_cand1, ub), lb);
        
        % 奖励计算（基于上一代和当前代适应度）
        mu_old = mean(fitness_old);
        mu_new = mean(fitness);
        sigma_old = std(fitness_old);
        improvement = mu_old - mu_new;
        R_t = improvement / (sigma_old + eps_val);
        R_t = min(1, max(-1, R_t));
        reward = R_t;
        
        % 计算激活强度并更新Q表
        omega = D' * I;
        max_q_next = max(Q_table, [], 3);
        alpha=1-(0.9*Iter/Max_iter);% 学习率
        for d_idx = 1:3
            for i_idx = 1:3
                w = omega(d_idx, i_idx);
                if w == 0, continue; end
                Q_table(d_idx, i_idx, prev_action) = Q_table(d_idx, i_idx, prev_action) ...
                    + alpha * w * (prev_reward + gamma * max_q_next(d_idx,i_idx) ...
                    - Q_table(d_idx, i_idx, prev_action));
            end
        end
        prev_D = D; prev_I = I; prev_action = selected_action; prev_reward = reward;
    end

        % ---------- 2.2 LSAM 逃逸（仅阶段3，生成另一候选） ----------
    Prey_cand2 = Prey_cand;   % 默认与MPA候选相同
    if Iter >= 2 * Max_iter / 3
        % 计算梯度模长（基于上一代的 stepsize 和 Prey_old）
        % 注意：此梯度计算会增加一次适应度评估（每个个体扰动一次），但可接受
        Gradient = zeros(SearchAgents_no, 1);
        for i = 1:SearchAgents_no
            h_i = stepsize(i, :);
            x_i_h = Prey_old(i, :) + h_i;
            x_i_h = max(min(x_i_h, ub), lb);
            f_x_h = fobj(x_i_h);
            delta_f = f_x_h - fitness_old(i);
            h_norm = norm(h_i) + eps_val;
            Gradient(i) = abs(delta_f) / h_norm;
        end
        
        % 计算景观崎岖度 R_landscape
        dist_m = sum(abs(Prey_old - Top_predator_pos), 2);
        [~, sort_idx] = sort(dist_m);
        c = 0;
        for m = 2:(SearchAgents_no-1)
            idx_prev = sort_idx(m-1);
            idx_curr = sort_idx(m);
            idx_next = sort_idx(m+1);
            cond_fitness = (fitness_old(idx_curr) < fitness_old(idx_prev)) && ...
                           (fitness_old(idx_curr) < fitness_old(idx_next));
            cond_gradient = (Gradient(idx_curr) < Gradient(idx_prev)) && ...
                            (Gradient(idx_curr) < Gradient(idx_next));
            if cond_fitness && cond_gradient
                c = c + 1;
            end
        end
        R_landscape = c / max(1, SearchAgents_no);
        pCR = 0.2 + 0.6 * R_landscape;
        
        % 选取距离最远的3个个体作为向导
        num_far = min(3, SearchAgents_no);
        far_idx = sort_idx(end-num_far+1:end);
        
        % 为每个个体生成逃逸候选解（向量化内层维度）
        Prey_cand2 = Prey_cand;   % 初始为 MPA 结果
        for i = 1:SearchAgents_no
            k = far_idx(randi(num_far));
            BF1 = 1 + round(rand());
            mutualVector = (Prey_old(i, :) + Prey_old(k, :)) / 2;
            V_i = Prey_old(k, :) + P * CF * RL(i, :) .* (RL(i, :) .* Prey_old(i, :) - BF1 * mutualVector);
            j_rand = randi(dim);
            mask = (rand(1, dim) <= pCR) | ((1:dim) == j_rand);
            Prey_cand2(i, mask) = V_i(mask);
        end
        Prey_cand2 = max(min(Prey_cand2, ub), lb);
    end
    
    % ---------- 2.3 统一评估候选解 ----------
    % ---------- 2.4 统一评估三个候选 ----------
    fitness_cand  = zeros(SearchAgents_no,1);
    fitness_cand1 = zeros(SearchAgents_no,1);
    fitness_cand2 = zeros(SearchAgents_no,1);
    for i = 1:SearchAgents_no
        fitness_cand(i)  = fobj(Prey_cand(i,:));
        fitness_cand1(i) = fobj(Prey_cand1(i,:));
        fitness_cand2(i) = fobj(Prey_cand2(i,:));
    end

    % ---------- 2.5 贪婪保留 + 劣化包容 ----------
    final_fitness = fitness_old;
    final_Prey = Prey_old;
    accept_flag = false(SearchAgents_no,1);

    % 第一步：贪婪选择最优候选（优于 old 则接受）
    for i = 1:SearchAgents_no
        best_fit = fitness_old(i);
        best_Prey = Prey_old(i,:);
        if fitness_cand(i) < best_fit
            best_fit = fitness_cand(i);
            best_Prey = Prey_cand(i,:);
        end
        if fitness_cand1(i) < best_fit
            best_fit = fitness_cand1(i);
            best_Prey = Prey_cand1(i,:);
        end
        if fitness_cand2(i) < best_fit
            best_fit = fitness_cand2(i);
            best_Prey = Prey_cand2(i,:);
        end
        if best_fit < fitness_old(i)
            accept_flag(i) = true;
            final_fitness(i) = best_fit;
            final_Prey(i,:) = best_Prey;
        end
    end

    % 第二步：阶段3劣化包容
    if Iter >= 2*Max_iter/3
        [~, sort_idx] = sort(fitness_old);
        worst_num = max(1, floor(SearchAgents_no * 0.05));
        worst_idx = sort_idx(end-worst_num+1:end);
        for idx = worst_idx'
            if ~accept_flag(idx)
                dis_M = sum(abs(Prey_cand2(idx,:) - Prey_old(idx,:))) + eps_val;
                delta_f = abs(fitness_cand2(idx) - fitness_old(idx));
                threshold = exp(-(delta_f / dis_M));
                if rand() < threshold
                    accept_flag(idx) = true;
                    final_fitness(idx) = fitness_cand2(idx);
                    final_Prey(idx,:) = Prey_cand2(idx,:);
                end
            end
        end
    end

    % 最终更新种群与全局最优
    for i = 1:SearchAgents_no
        fitness(i) = final_fitness(i);
        Prey(i,:) = final_Prey(i,:);
        if fitness(i) < Top_predator_fit
            Top_predator_fit = fitness(i);
            Top_predator_pos = Prey(i,:);
        end
    end
    
    % ---------- 2.6 FADs 效应 ----------
    if rand() < FADs
        U = rand(SearchAgents_no, dim) < FADs;
        Prey = Prey + CF * ((Xmin + rand(SearchAgents_no, dim) .* (Xmax - Xmin)) .* U);
    else
        r = rand();
        Rs = size(Prey, 1);
        stepsize_fad = (FADs*(1-r)+r) * (Prey(randperm(Rs), :) - Prey(randperm(Rs), :));
        Prey = Prey + stepsize_fad;
    end
    Prey = max(min(Prey, ub), lb);
    
    % ---------- 2.7 精英引导与准反向学习 ----------
    [~, elite_idx] = sort(fitness);
    Elite_Prey = Prey(elite_idx(1:elite_num), :);
    % 计算加权重心
    elite_fitness = fitness(elite_idx(1:elite_num));
    w_grad = (max(elite_fitness) - elite_fitness) / (max(elite_fitness) - min(elite_fitness) + eps_val);
    w_grad = w_grad / sum(w_grad);
    Elite_G = sum(w_grad .* Elite_Prey, 1);
    % 准反向学习（仅对部分个体，避免全种群评估）
    [Prey, fitness] = quasi_oppositional_learning(Prey, lb, ub, Elite_G, fobj, fitness);
    
    % 更新全局最优
    [min_fit, min_idx] = min(fitness);
    if min_fit < Top_predator_fit
        Top_predator_fit = min_fit;
        Top_predator_pos = Prey(min_idx, :);
    end
    
    Convergence_curve(Iter) = Top_predator_fit;
end
end

% ========== 辅助函数==========
function [pop_new, fitness_new] = quasi_oppositional_learning(pop, lb, ub, Elite_G, fobj, fitness_old)
    % 与原代码相同，但向量化内层维度（已向量化）
    S = size(pop,1); n = size(pop,2);
    if isscalar(lb), lb = lb*ones(1,n); end
    if isscalar(ub), ub = ub*ones(1,n); end
    if isscalar(Elite_G), Elite_G = Elite_G*ones(1,n); end
    pop_new = pop;
    fitness_new = fitness_old;
    pop_qo = zeros(S,n);
    for i = 1:S
        for j = 1:n
            mid_ij = Elite_G(j);
            opp_ij = 2*mid_ij - pop(i,j);
            if mid_ij <= opp_ij
                pop_qo(i,j) = mid_ij + (opp_ij - mid_ij)*rand();
            else
                pop_qo(i,j) = opp_ij + (mid_ij - opp_ij)*rand();
            end
            pop_qo(i,j) = max(min(pop_qo(i,j), ub(j)), lb(j));
        end
        fit_qo = fobj(pop_qo(i,:));
        if fit_qo < fitness_old(i)
            pop_new(i,:) = pop_qo(i,:);
            fitness_new(i) = fit_qo;
        end
    end
end




%% 主函数：计算拥挤度加权的平均距离多样性
function [diversity, normalized_cd] = crowdingWeightedDiversity(population)
% 输入：
%   population - 二维矩阵，大小为 N×D，N为种群规模，D为空间维度（决策/目标维度）
% 输出：
%   diversity - 标量，种群多样性值（越大表示多样性越高）
%   normalized_cd - 一维数组，大小为 N×1，各归一化后的拥挤度

% 步骤1：对种群进行最小-最大归一化
normalized_pop = minMaxNormalize(population);
[N, D] = size(normalized_pop);

% 步骤2：计算原始拥挤度
cd = calculateCrowdingDistance(normalized_pop);

% 步骤3：归一化拥挤度到[0,1]
normalized_cd = normalizeCrowdingDistance(cd);

% 步骤4：计算所有个体对的加权距离和
total_weighted_distance = 0;
pair_count = 0;

for i = 1:N
    for j = i+1:N
        % 计算个体i和j的欧氏距离
        distance = norm(normalized_pop(i,:) - normalized_pop(j,:));
        % 计算个体对的权重（归一化拥挤度均值）
        weight = (normalized_cd(i) + normalized_cd(j)) / 2;
        % 累加加权距离
        total_weighted_distance = total_weighted_distance + weight * distance;
        pair_count = pair_count + 1;
    end
end

% 步骤5：计算平均加权距离（多样性指标）
if pair_count == 0
    diversity = 0;
else
    diversity = (2 / (N * (N - 1))) * total_weighted_distance;
end
end


%% 子函数1：最小-最大归一化
function normalized_pop = minMaxNormalize(population)
% 按维度计算最小值和最大值
min_vals = min(population, [], 1);
max_vals = max(population, [], 1);
% 处理分母为0的情况（某维度所有值相同）
ranges = max_vals - min_vals;
ranges(ranges == 0) = 1e-8; % 避免除零错误
% 归一化计算
normalized_pop = (population - min_vals) ./ ranges;
end

%% 子函数2：计算NSGA-II经典拥挤度（原始值）
function crowding_distances = calculateCrowdingDistance(population)
[N, D] = size(population);
crowding_distances = zeros(N, 1); % 列向量存储拥挤度

% 对每个维度计算拥挤度贡献
for dim = 1:D
    % 按当前维度排序，获取排序后的索引（MATLAB索引从1开始）
    [sorted_pop, sorted_indices] = sort(population(:, dim));

    % 边界个体设为无穷大（表示最稀疏）
    crowding_distances(sorted_indices(1)) = inf;
    crowding_distances(sorted_indices(end)) = inf;

    % 中间个体计算相邻距离差
    if N > 2 % 种群规模≤2时，中间个体无意义
        dim_range = sorted_pop(end) - sorted_pop(1);
        % 遍历中间个体（排除首尾）
        for i = 2:N-1
            prev_val = sorted_pop(i-1);
            next_val = sorted_pop(i+1);
            crowding_distances(sorted_indices(i)) = crowding_distances(sorted_indices(i)) + ...
                (next_val - prev_val) / dim_range;
        end
    end
end
end

%% 子函数3：将原始拥挤度归一化到[0,1]
function normalized_cd = normalizeCrowdingDistance(crowding_distances)
normalized_cd = zeros(size(crowding_distances));

% 提取非无穷大的拥挤度用于归一化
finite_cd = crowding_distances(~isinf(crowding_distances));
if isempty(finite_cd)
    return; % 极端情况：所有个体都是边界个体
end

min_cd = min(finite_cd);
max_cd = max(finite_cd);
cd_range = max_cd - min_cd;

% 处理范围为0的情况（所有非边界个体拥挤度相同）
if cd_range == 0
    cd_range = 1e-8;
end

% 边界个体设为1，其他归一化
for i = 1:length(crowding_distances)
    if isinf(crowding_distances(i))
        normalized_cd(i) = 1.0;
    else
        normalized_cd(i) = (crowding_distances(i) - min_cd) / cd_range;
    end
end
end


function membership = calc_d_membership(x)
% 分段线性隶属度函数：低(梯形)/中(三角形)/高(梯形)
% 输入：x - 标量，归一化多样性值（∈[0,1]）
% 输出：membership - 1×3数组，[低,中,高]，每类>0，和为1

x = max(min(x, 1), 0);

mu_Low   = 0.05;
mu_Medium= 0.05;
mu_High  = 0.05;

% 低多样性 梯形
if x >= 0 && x <= 0.2
    mu_Low = 0.95;
elseif x > 0.2 && x < 0.4
    mu_Low = 0.95 - 4.5 * (x - 0.2);
end

% 中多样性 三角形
if x > 0.2 && x < 0.4
    mu_Medium = 0.05 + 4.5 * (x - 0.2);
elseif x >= 0.4 && x < 0.6
    mu_Medium = 0.95;
elseif x >= 0.6 && x < 0.8
    mu_Medium = 0.95 - 4.5 * (x - 0.6);
end

% 高多样性 梯形
if x > 0.6 && x <= 0.8
    mu_High = 0.05 + 4.5 * (x - 0.6);
elseif x >= 0.8 && x <= 1
    mu_High = 0.95;
end

% 避免绝对 0（添加极小值）
eps_val = 1e-4;
mu_Low   = max(mu_Low, eps_val);
mu_Medium= max(mu_Medium, eps_val);
mu_High  = max(mu_High, eps_val);

% 归一化使和为 1
total = mu_Low + mu_Medium + mu_High;
membership = [mu_Low, mu_Medium, mu_High] / total;
membership = round(membership, 4);
end
function membership = calc_i_membership(iter, max_iter)
% 严格按论文公式：前期线性下降，中期梯形，后期线性上升
if max_iter == 0
    I = 0;
else
    I = iter / max_iter;
end
I = max(min(I, 1), 0);

a = 1/3;
b = 2/3;

early = 0;
middle = 0;
late = 0;

% 前期 (0 ≤ I ≤ 1/3)
if I >= 0 && I <= a
    early = 1 - 3*I;
end

% 中期 (1/3 ≤ I ≤ 2/3)
if I >= a && I <= 1/2
    middle = 6*I - 2;
elseif I > 1/2 && I <= b
    middle = 4 - 6*I;
end

% 后期 (2/3 ≤ I ≤ 1)
if I >= b && I <= 1
    late = 3*I - 2;
end

eps_val = 1e-4;
early = max(early, eps_val);
middle = max(middle, eps_val);
late = max(late, eps_val);

total = early + middle + late;
membership = [early, middle, late] / total;
membership = round(membership, 4);
end


function [action_prob, action_q, rule_activation] = fuzzy_defuzzification(D_mem, I_mem, rules,varargin)
% 通用模糊去模糊化函数（纯 action_q 驱动重心法，无预设论域值）
% 输入参数：
%   D_mem: 多样性D的隶属度向量，格式[低D, 中D, 高D]（长度=3）
%   I_mem: 迭代阶段I的隶属度向量，格式[前期, 中期, 后期]（长度=3）
%   varargin: 可选参数（保留以兼容原调用格式，无实际作用）
% 输出参数：
%   action_prob: 动作概率向量，格式[探索概率, 平衡概率, 开发概率]
%   action_q: 动作加权Q值向量，格式[探索Q, 平衡Q, 开发Q]
%   rule_activation: 9条规则的激活度向量（用于验证）

% ====================== 1. 参数初始化 ======================


% 校验输入向量长度
if length(D_mem) ~= 3 || length(I_mem) ~= 3
    error('D_mem和I_mem必须是长度为3的向量！');
end

% ====================== 2. 9条模糊规则（通用规则库） ======================
rule_num = size(rules, 1);  % 规则数量

% ====================== 3. 计算每条规则的激活度 ======================
rule_activation = zeros(1, rule_num);
for i = 1:rule_num
    d_cat = rules(i, 1);   % 规则对应的D类别（1=低/2=中/3=高）
    i_cat = rules(i, 2);   % 规则对应的I类别（1=前/2=中/3=后）
    rule_activation(i) = D_mem(d_cat) * I_mem(i_cat);  % 激活度核心公式
end

% ====================== 4. 累加每个动作的加权Q值（激活度×动作Q值） ======================
action_q = zeros(1, 3);  % 初始化动作加权Q值
for i = 1:rule_num
    activation = rule_activation(i);
    q1 = rules(i, 3);  % 探索动作Q值
    q2 = rules(i, 4);  % 平衡动作Q值
    q3 = rules(i, 5);  % 开发动作Q值

    action_q(1) = action_q(1) + activation * q1;  % 探索加权Q值
    action_q(2) = action_q(2) + activation * q2;  % 平衡加权Q值
    action_q(3) = action_q(3) + activation * q3;  % 开发加权Q值
end

% ====================== 5. 纯 action_q 驱动的重心法去模糊化 → 动作概率 ======================
sum_q = sum(action_q);
% 步骤1：计算价值重心（无预设论域值，基于action_q占比）
if sum_q == 0  % 边界处理：所有Q值为0，等概率
    centroid = 2;
else
    value_ratio = action_q / sum_q;  % 动作价值占比（核心依据）
    action_index = [1, 2, 3];        % 动作索引（仅区分动作，非论域值）
    centroid = sum(action_index .* value_ratio);  % 加权平均计算重心
end

% 步骤2：映射为动作概率（贴合action_q价值导向）
action_prob = zeros(1, 3);
if centroid <= 1
    action_prob = [1, 0, 0];
elseif centroid >= 3
    action_prob = [0, 0, 1];
else
    action_prob(1) = max(0, (3 - centroid) / 2);  % 探索概率
    action_prob(3) = max(0, (centroid - 1) / 2);  % 开发概率
    action_prob(2) = 1 - action_prob(1) - action_prob(3);  % 平衡概率
end

% 浮点误差修正：确保概率和为1
action_prob = action_prob / sum(action_prob);
end


function Q_table = init_Q_table(rules)

% 2. 初始化Q表（D类别×I类别×动作 → 3×3×3）
Q_table = zeros(3, 3, 3);

% 3. 遍历规则矩阵，将模糊规则初始Q值赋值到Q表
for r = 1:size(rules, 1)
    d_cat = rules(r, 1);   % D类别（1=低/2=中/3=高）
    i_cat = rules(r, 2);   % I类别（1=前/2=中/3=后）
    % 赋值对应动作的初始Q值
    Q_table(d_cat, i_cat, 1) = rules(r, 3); % 探索动作(1)
    Q_table(d_cat, i_cat, 2) = rules(r, 4); % 平衡动作(2)
    Q_table(d_cat, i_cat, 3) = rules(r, 5); % 开发动作(3)
end

end

function [z] = levy(n,m,beta)

    num = gamma(1+beta)*sin(pi*beta/2); % used for Numerator 
    
    den = gamma((1+beta)/2)*beta*2^((beta-1)/2); % used for Denominator

    sigma_u = (num/den)^(1/beta);% Standard deviation

    u = random('Normal',0,sigma_u,n,m); 
    
    v = random('Normal',0,1,n,m);

    z =u./(abs(v).^(1/beta));

  
end