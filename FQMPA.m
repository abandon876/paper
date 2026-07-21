function [Top_predator_fit, Top_predator_pos, Convergence_curve] = FQMPA(SearchAgents_no, Max_iter, lb, ub, dim, fobj)
% FQMPA: Fuzzy Q-learning Marine Predators Algorithm
% An improved MPA variant integrating fuzzy Q-learning, gradient-oriented
% elite selection, and landscape-aware adaptive regulation.
%
% Input:
%   SearchAgents_no - population size
%   Max_iter        - maximum number of iterations
%   lb, ub          - lower and upper bounds of the search space
%   dim             - problem dimension
%   fobj            - objective function handle
% Output:
%   Top_predator_fit   - best fitness value found
%   Top_predator_pos   - best position found
%   Convergence_curve  - convergence history over iterations

% ========== 1. Initialization ==========
% Initialize the best solution
Top_predator_pos = zeros(1, dim);
Top_predator_fit = inf;
Convergence_curve = zeros(1, Max_iter);

% Generate initial population
Prey = initialization(SearchAgents_no, dim, ub, lb);
fitness = inf(SearchAgents_no, 1);

% Boundary handling and initial fitness evaluation
for i = 1:SearchAgents_no
    Prey(i, :) = max(min(Prey(i, :), ub), lb);
    fitness(i) = fobj(Prey(i, :));
    if fitness(i) < Top_predator_fit
        Top_predator_fit = fitness(i);
        Top_predator_pos = Prey(i, :);
    end
end

% Pre-compute boundary matrices for FADs effect
Xmin = repmat(lb, SearchAgents_no, 1);
Xmax = repmat(ub, SearchAgents_no, 1);

% MPA parameters
FADs = 0.2;     % Fish Aggregating Devices probability
P = 0.5;        % Mutation step size constant

% ========== FQAD: Fuzzy Q-learning Adaptive Decision ==========
% 9 fuzzy rules: each row = [D_category, I_category]
% Categories: 1=Low/Early, 2=Medium/Middle, 3=High/Late
rules = [1,1; 2,1; 3,1; 1,2; 2,2; ...
         3,2; 1,3; 2,3; 3,3];
Q_table = zeros(3, 3, 3);   % Q-table initialized to zero
selected_action = 1;
gamma = 0.9;                % Discount factor for Q-learning

% Variables for Q-table update (previous state)
prev_D = 1; prev_I = 1; prev_action = 1; prev_reward = 1;

% Sliding window for diversity history (50 generations)
diversity_arr = zeros(1, 50);
eps_val = 1e-8;

% ========== GESM: Gradient-oriented Elite Selection ==========
elite_ratio = 0.5;          % Elite proportion (M = 50% of population)
elite_num = round(SearchAgents_no * elite_ratio);

% ========== 2. Main Loop ==========
for Iter = 1:Max_iter
    % Save previous generation for memory and gradient calculation
    Prey_old = Prey;
    fitness_old = fitness;
    
    % Common quantities for MPA update
    CF = (1 - Iter/Max_iter)^(2*Iter/Max_iter);   % Adaptive step size parameter
    RL = 0.05 * levy(SearchAgents_no, dim, 1.5);   % Lévy flight random numbers
    RB = randn(SearchAgents_no, dim);              % Brownian motion random numbers
    Elite = repmat(Top_predator_pos, SearchAgents_no, 1);
    
    % ---------- 2.1 MPA Three-Phase Position Update ----------
    % Phase 1: High velocity ratio -> Global exploration
    if Iter < Max_iter/3
        stepsize = Elite - RB .* Prey;
        Prey_cand = Prey + P * rand(SearchAgents_no, dim) .* RB .* stepsize;
        
    % Phase 2: Equal velocity ratio -> Transition from exploration to exploitation
    elseif Iter < 2*Max_iter/3
        mid = floor(SearchAgents_no/2);
        stepsize = zeros(SearchAgents_no, dim);
        Prey_cand = Prey;
        % First half: exploration via Lévy flight
        stepsize(1:mid, :) = Elite(1:mid, :) - RL(1:mid, :) .* Prey(1:mid, :);
        Prey_cand(1:mid, :) = Prey(1:mid, :) + P * rand(mid, dim) .* RL(1:mid, :) .* stepsize(1:mid, :);
        % Second half: exploitation via Brownian motion
        stepsize(mid+1:end, :) = RB(mid+1:end, :) .* Elite(mid+1:end, :) - Prey(mid+1:end, :);
        Prey_cand(mid+1:end, :) = Elite(mid+1:end, :) + P * CF * RB(mid+1:end, :) .* stepsize(mid+1:end, :);
        
    % Phase 3: Low velocity ratio -> Local exploitation
    else
        stepsize = RL .* Elite - Prey;
        Prey_cand = Elite + P * CF * RL .* stepsize;
    end
    Prey_cand = max(min(Prey_cand, ub), lb);   % Boundary clipping
    
    Prey_cand1 = Prey_cand;   % Initialize FQAD candidate as MPA candidate
    
    % ---------- 2.2 FQAD: Fuzzy Q-learning Adaptive Decision ----------
    % FQAD is activated after 50 iterations (once the sliding window is stable)
    if Iter > 50
        % Compute population diversity using crowding distance
        [diversity, ~] = crowdingWeightedDiversity(Prey);
        diversity_arr(mod(Iter-1, 50)+1) = diversity;
        
        % Z-score normalization using sliding window statistics
        div_mean = mean(diversity_arr);
        div_std = std(diversity_arr);
        if div_std == 0
            norm_d = 0;
        else
            norm_d = (diversity - (div_mean - 3*div_std)) / (6*div_std);
            norm_d = max(0, min(1, norm_d));
        end
        
        % Fuzzification: compute membership degrees for D and I
        D = calc_d_membership(norm_d);
        I = calc_i_membership(Iter, Max_iter);
        
        % Defuzzification: compute action probabilities via centroid method
        [action_prob, ~, ~] = fuzzy_defuzzification(D, I, rules, Q_table);
        
        % Action selection: roulette wheel sampling
        r = rand();
        if r < action_prob(1)
            selected_action = 1;   % Exploration
        elseif r < action_prob(1)+action_prob(2)
            selected_action = 2;   % Balance
        else
            selected_action = 3;   % Exploitation
        end
        
        % Apply the selected action to generate candidate solutions
        for i = 1:SearchAgents_no
            % Randomly select two distinct individuals (r1, r2 != i)
            r1 = randi(SearchAgents_no); while r1 == i, r1 = randi(SearchAgents_no); end
            r2 = randi(SearchAgents_no); while r2 == i || r2 == r1, r2 = randi(SearchAgents_no); end
            switch selected_action
                case 1  % Pure exploration
                    Prey_cand1(i,:) = Prey(i,:) + (1-P) * (Prey(r1,:) - Prey(r2,:));
                case 2  % Balance: elite guidance + differential perturbation
                    Prey_cand1(i,:) = Prey(i,:) + (1-P)*(Elite(i,:)-Prey(i,:)) + (1-P)*(Prey(r1,:)-Prey(r2,:));
                case 3  % Pure exploitation: elite-centered fine-tuning
                    Prey_cand1(i,:) = Elite(i,:) + CF * (1-P) * (Prey(r1,:)-Prey(r2,:));
            end
        end
        Prey_cand1 = max(min(Prey_cand1, ub), lb);
        
        % ---------- Reward Calculation ----------
        % Continuous reward: normalized improvement in mean fitness (Eq. 17)
        mu_old = mean(fitness_old);
        mu_new = mean(fitness);
        sigma_old = std(fitness_old);
        improvement = mu_old - mu_new;
        R_t = improvement / (sigma_old + eps_val);
        R_t = min(1, max(-1, R_t));   % Clip to [-1, 1]
        reward = R_t;
        
        % ---------- Q-table Weighted Update ----------
        % Compute activation strengths: omega = membership(D) * membership(I)
        omega = D' * I;
        max_q_next = max(Q_table, [], 3);
        alpha = 1 - (0.9 * Iter / Max_iter);   % Learning rate (decaying)
        
        for d_idx = 1:3
            for i_idx = 1:3
                w = omega(d_idx, i_idx);
                if w == 0, continue; end
                % Weighted Q-learning update (Eq. 18)
                Q_table(d_idx, i_idx, prev_action) = Q_table(d_idx, i_idx, prev_action) ...
                    + alpha * w * (prev_reward + gamma * max_q_next(d_idx,i_idx) ...
                    - Q_table(d_idx, i_idx, prev_action));
            end
        end
        
        % Save current state for next iteration's Q-update
        prev_D = D; prev_I = I; prev_action = selected_action; prev_reward = reward;
    end

    % ---------- 2.3 LSAM: Landscape-Aware Adaptive Regulation ----------
    % LSAM is activated only in Phase 3 (late convergence stage)
    Prey_cand2 = Prey_cand;   % Default: MPA candidate
    if Iter >= 2 * Max_iter / 3
        % Compute pseudo-gradient magnitude for each individual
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
        
        % Compute landscape ruggedness index R
        dist_m = sum(abs(Prey_old - Top_predator_pos), 2);
        [~, sort_idx] = sort(dist_m);
        c = 0;
        for m = 2:(SearchAgents_no-1)
            idx_prev = sort_idx(m-1);
            idx_curr = sort_idx(m);
            idx_next = sort_idx(m+1);
            % Local valley detection: fitness and gradient both lower than neighbors
            cond_fitness = (fitness_old(idx_curr) < fitness_old(idx_prev)) && ...
                           (fitness_old(idx_curr) < fitness_old(idx_next));
            cond_gradient = (Gradient(idx_curr) < Gradient(idx_prev)) && ...
                            (Gradient(idx_curr) < Gradient(idx_next));
            if cond_fitness && cond_gradient
                c = c + 1;
            end
        end
        R_landscape = c / max(1, SearchAgents_no);
        pCR = 0.2 + 0.6 * R_landscape;   % Dynamic crossover probability
        
        % Select the K farthest individuals as escape guides (K = 3)
        num_far = min(3, SearchAgents_no);
        far_idx = sort_idx(end-num_far+1:end);
        
        % Generate escape candidate solutions for each individual
        Prey_cand2 = Prey_cand;
        for i = 1:SearchAgents_no
            k = far_idx(randi(num_far));
            BF1 = 1 + round(rand());
            mutualVector = (Prey_old(i, :) + Prey_old(k, :)) / 2;
            % Escape vector via mutual-learning mutation (Eq. 28)
            V_i = Prey_old(k, :) + P * CF * RL(i, :) .* (RL(i, :) .* Prey_old(i, :) - BF1 * mutualVector);
            % Binomial crossover (Eq. 29)
            j_rand = randi(dim);
            mask = (rand(1, dim) <= pCR) | ((1:dim) == j_rand);
            Prey_cand2(i, mask) = V_i(mask);
        end
        Prey_cand2 = max(min(Prey_cand2, ub), lb);
    end
    
    % ---------- 2.4 Unified Fitness Evaluation of All Candidates ----------
    % Evaluate three candidate populations: MPA, FQAD, and LSAM
    fitness_cand  = zeros(SearchAgents_no,1);
    fitness_cand1 = zeros(SearchAgents_no,1);
    fitness_cand2 = zeros(SearchAgents_no,1);
    for i = 1:SearchAgents_no
        fitness_cand(i)  = fobj(Prey_cand(i,:));
        fitness_cand1(i) = fobj(Prey_cand1(i,:));
        fitness_cand2(i) = fobj(Prey_cand2(i,:));
    end

    % ---------- 2.5 Greedy Selection with Metropolis Acceptance ----------
    final_fitness = fitness_old;
    final_Prey = Prey_old;
    accept_flag = false(SearchAgents_no,1);

    % Step 1: Greedy selection (keep the best among old + three candidates)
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

    % Step 2: Metropolis acceptance for LSAM candidates (Phase 3 only)
    % Accepts temporarily worse solutions to escape local traps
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

    % Update population and global best
    for i = 1:SearchAgents_no
        fitness(i) = final_fitness(i);
        Prey(i,:) = final_Prey(i,:);
        if fitness(i) < Top_predator_fit
            Top_predator_fit = fitness(i);
            Top_predator_pos = Prey(i,:);
        end
    end
    
    % ---------- 2.6 FADs Effect ----------
    % Fish Aggregating Devices effect to escape local optima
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
    
    % ---------- 2.7 GESM-CQOBL: Elite Selection and Quasi-Opposition Learning ----------
    % Select top M individuals as elites based on fitness
    [~, elite_idx] = sort(fitness);
    Elite_Prey = Prey(elite_idx(1:elite_num), :);
    
    % Compute weighted centroid of elites (Eq. 22)
    elite_fitness = fitness(elite_idx(1:elite_num));
    w_grad = (max(elite_fitness) - elite_fitness) / (max(elite_fitness) - min(elite_fitness) + eps_val);
    w_grad = w_grad / sum(w_grad);
    Elite_G = sum(w_grad .* Elite_Prey, 1);
    
    % Quasi-oppositional learning around the weighted centroid (Eqs. 23-25)
    [Prey, fitness] = quasi_oppositional_learning(Prey, lb, ub, Elite_G, fobj, fitness);
    
    % Update global best
    [min_fit, min_idx] = min(fitness);
    if min_fit < Top_predator_fit
        Top_predator_fit = min_fit;
        Top_predator_pos = Prey(min_idx, :);
    end
    
    Convergence_curve(Iter) = Top_predator_fit;
end
end


% ========== Auxiliary Functions ==========

function [pop_new, fitness_new] = quasi_oppositional_learning(pop, lb, ub, Elite_G, fobj, fitness_old)
% Quasi-Oppositional Learning (QOBL) around a dynamic weighted centroid.
%
% Input:
%   pop         - current population (S x n)
%   lb, ub      - lower and upper bounds
%   Elite_G     - weighted centroid of elites
%   fobj        - objective function handle
%   fitness_old - fitness of current population
% Output:
%   pop_new     - updated population after QOBL
%   fitness_new - updated fitness values
    S = size(pop,1); n = size(pop,2);
    if isscalar(lb), lb = lb*ones(1,n); end
    if isscalar(ub), ub = ub*ones(1,n); end
    if isscalar(Elite_G), Elite_G = Elite_G*ones(1,n); end
    
    pop_new = pop;
    fitness_new = fitness_old;
    pop_qo = zeros(S,n);
    
    for i = 1:S
        for j = 1:n
            % Centroid-based opposite point (Eq. 23)
            mid_ij = Elite_G(j);
            opp_ij = 2*mid_ij - pop(i,j);
            % Quasi-opposite: random sample between centroid and opposite point (Eq. 24)
            if mid_ij <= opp_ij
                pop_qo(i,j) = mid_ij + (opp_ij - mid_ij)*rand();
            else
                pop_qo(i,j) = opp_ij + (mid_ij - opp_ij)*rand();
            end
            pop_qo(i,j) = max(min(pop_qo(i,j), ub(j)), lb(j));
        end
        % Greedy selection: keep the better solution (Eq. 25)
        fit_qo = fobj(pop_qo(i,:));
        if fit_qo < fitness_old(i)
            pop_new(i,:) = pop_qo(i,:);
            fitness_new(i) = fit_qo;
        end
    end
end


function [diversity, normalized_cd] = crowdingWeightedDiversity(population)
% Compute crowding-distance weighted average diversity.
%
% Input:
%   population - N x D matrix (N individuals, D dimensions)
% Output:
%   diversity      - scalar diversity measure (larger = more diverse)
%   normalized_cd  - N x 1 normalized crowding distances
%
% Steps:
%   1. Min-max normalize the population
%   2. Compute raw crowding distances (NSGA-II style)
%   3. Normalize crowding distances to [0,1]
%   4. Compute weighted average pairwise distance

    % Step 1: Min-max normalization
    normalized_pop = minMaxNormalize(population);
    [N, D] = size(normalized_pop);

    % Step 2: Compute raw crowding distances
    cd = calculateCrowdingDistance(normalized_pop);

    % Step 3: Normalize crowding distances to [0,1]
    normalized_cd = normalizeCrowdingDistance(cd);

    % Step 4: Compute weighted average pairwise distance
    total_weighted_distance = 0;
    pair_count = 0;
    for i = 1:N
        for j = i+1:N
            distance = norm(normalized_pop(i,:) - normalized_pop(j,:));
            weight = (normalized_cd(i) + normalized_cd(j)) / 2;
            total_weighted_distance = total_weighted_distance + weight * distance;
            pair_count = pair_count + 1;
        end
    end

    if pair_count == 0
        diversity = 0;
    else
        diversity = (2 / (N * (N - 1))) * total_weighted_distance;
    end
end


function normalized_pop = minMaxNormalize(population)
% Min-max normalization per dimension.
    min_vals = min(population, [], 1);
    max_vals = max(population, [], 1);
    ranges = max_vals - min_vals;
    ranges(ranges == 0) = 1e-8;
    normalized_pop = (population - min_vals) ./ ranges;
end


function crowding_distances = calculateCrowdingDistance(population)
% NSGA-II style crowding distance computation.
    [N, D] = size(population);
    crowding_distances = zeros(N, 1);

    for dim = 1:D
        [sorted_pop, sorted_indices] = sort(population(:, dim));
        crowding_distances(sorted_indices(1)) = inf;
        crowding_distances(sorted_indices(end)) = inf;
        if N > 2
            dim_range = sorted_pop(end) - sorted_pop(1);
            for i = 2:N-1
                prev_val = sorted_pop(i-1);
                next_val = sorted_pop(i+1);
                crowding_distances(sorted_indices(i)) = crowding_distances(sorted_indices(i)) + ...
                    (next_val - prev_val) / dim_range;
            end
        end
    end
end


function normalized_cd = normalizeCrowdingDistance(crowding_distances)
% Normalize crowding distances to [0,1], with boundary individuals set to 1.
    normalized_cd = zeros(size(crowding_distances));
    finite_cd = crowding_distances(~isinf(crowding_distances));
    if isempty(finite_cd)
        return;
    end

    min_cd = min(finite_cd);
    max_cd = max(finite_cd);
    cd_range = max_cd - min_cd;
    if cd_range == 0
        cd_range = 1e-8;
    end

    for i = 1:length(crowding_distances)
        if isinf(crowding_distances(i))
            normalized_cd(i) = 1.0;
        else
            normalized_cd(i) = (crowding_distances(i) - min_cd) / cd_range;
        end
    end
end


function membership = calc_i_membership(iter, max_iter)
% Membership function for iteration progress (I).
% Fuzzifies I into three fuzzy sets: Early, Middle, Late.
%
% Input:
%   iter     - current iteration number
%   max_iter - maximum iteration number
% Output:
%   membership - 1x3 vector [Early, Middle, Late], sum = 1

    if max_iter == 0
        I = 0;
    else
        I = iter / max_iter;
    end
    I = max(min(I, 1), 0);

    early = 0; middle = 0; late = 0;

    % Early: decreasing linear (peak at I=0)
    if I >= 0 && I <= 1/2
        early = 1 - 2*I;
    end

    % Middle: triangular (peak at I=0.5)
    if I >= 0 && I <= 1/2
        middle = 2*I;
    elseif I > 1/2 && I <= 1
        middle = 2 - 2*I;
    end

    % Late: increasing linear (peak at I=1)
    if I >= 1/2 && I <= 1
        late = 2*I - 1;
    end

    % Avoid zero values and normalize to sum = 1
    eps_val = 1e-4;
    early = max(early, eps_val);
    middle = max(middle, eps_val);
    late = max(late, eps_val);
    sum_mem = early + middle + late;
    membership = [early, middle, late] / sum_mem;
end


function membership = calc_d_membership(x)
% Membership function for population diversity (D).
% Fuzzifies D into three fuzzy sets: Low, Medium, High.
%
% Input:
%   x - normalized diversity value in [0,1]
% Output:
%   membership - 1x3 vector [Low, Medium, High], sum = 1

    x = max(min(x, 1), 0);

    mu_Low   = 0.05;
    mu_Medium= 0.05;
    mu_High  = 0.05;

    % Low diversity: trapezoidal (saturation at low values)
    if x >= 0 && x <= 0.2
        mu_Low = 0.95;
    elseif x > 0.2 && x < 0.4
        mu_Low = 0.95 - 4.5 * (x - 0.2);
    end

    % Medium diversity: triangular (peak at x=0.5)
    if x > 0.2 && x < 0.4
        mu_Medium = 0.05 + 4.5 * (x - 0.2);
    elseif x >= 0.4 && x < 0.6
        mu_Medium = 0.95;
    elseif x >= 0.6 && x < 0.8
        mu_Medium = 0.95 - 4.5 * (x - 0.6);
    end

    % High diversity: trapezoidal (saturation at high values)
    if x > 0.6 && x <= 0.8
        mu_High = 0.05 + 4.5 * (x - 0.6);
    elseif x >= 0.8 && x <= 1
        mu_High = 0.95;
    end

    % Avoid zero values and normalize to sum = 1
    eps_val = 1e-4;
    mu_Low   = max(mu_Low, eps_val);
    mu_Medium= max(mu_Medium, eps_val);
    mu_High  = max(mu_High, eps_val);
    total = mu_Low + mu_Medium + mu_High;
    membership = [mu_Low, mu_Medium, mu_High] / total;
    membership = round(membership, 4);
end


function [action_prob, action_q, rule_activation] = fuzzy_defuzzification(D_mem, I_mem, rules, Q_table)
% Centroid defuzzification for fuzzy Q-learning.
%
% Input:
%   D_mem   - 1x3 membership degrees of D [Low, Medium, High]
%   I_mem   - 1x3 membership degrees of I [Early, Middle, Late]
%   rules   - 9x2 matrix: each row = [D_category, I_category]
%   Q_table - 3x3x3 Q-table: Q_table(D_category, I_category, action)
% Output:
%   action_prob     - 1x3 action probabilities [Exploration, Balance, Exploitation]
%   action_q        - 1x3 weighted Q-values for each action
%   rule_activation - 1x9 activation strengths of all 9 rules

    % Input validation
    if length(D_mem) ~= 3 || length(I_mem) ~= 3
        error('D_mem and I_mem must be vectors of length 3.');
    end
    if size(rules, 1) ~= 9
        error('rules must contain 9 rules.');
    end

    rule_num = size(rules, 1);
    
    % 1. Compute activation strength for each rule (product of membership degrees)
    rule_activation = zeros(1, rule_num);
    for k = 1:rule_num
        d_cat = rules(k, 1);
        i_cat = rules(k, 2);
        rule_activation(k) = D_mem(d_cat) * I_mem(i_cat);
    end

    % 2. Compute weighted Q-values for each action
    action_q = zeros(1, 3);
    for k = 1:rule_num
        d_cat = rules(k, 1);
        i_cat = rules(k, 2);
        act = rule_activation(k);
        for a = 1:3
            action_q(a) = action_q(a) + act * Q_table(d_cat, i_cat, a);
        end
    end

    % 3. Centroid defuzzification -> action probabilities
    sum_q = sum(action_q);
    if sum_q == 0
        action_prob = [1/3, 1/3, 1/3];   % Equal probabilities when all Q-values are zero
    else
        action_prob = action_q / sum_q;
    end
end


function [z] = levy(n, m, beta)
% Generate Lévy flight random numbers.
%
% Input:
%   n     - number of rows
%   m     - number of columns
%   beta  - Lévy exponent parameter
% Output:
%   z     - n x m matrix of Lévy-distributed random numbers

    num = gamma(1+beta) * sin(pi*beta/2);
    den = gamma((1+beta)/2) * beta * 2^((beta-1)/2);
    sigma_u = (num/den)^(1/beta);
    u = random('Normal', 0, sigma_u, n, m);
    v = random('Normal', 0, 1, n, m);
    z = u ./ (abs(v).^(1/beta));
end
