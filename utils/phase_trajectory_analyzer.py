import numpy as np
import matplotlib.pyplot as plt

class PhaseTrajectoryAnalyzer:
    def __init__(self, time, series, L=10, percentile=0.25):
        self.time = time
        self.series = series
        self.L = L
        self.percentile = percentile

        self.x, self.v, self.colors = self._compute_velocity_and_colors()
        self.idx_candidates, self.times_candidates = self._compute_low_distance_percentile()
        self.permanence = self._analyze_permanence()

    def get_idx_candidates_and_permanence(self):
        return self.idx_candidates, self.permanence

    def _compute_velocity_and_colors(self):
        dt_vec = np.diff(self.time)
        time_scaling = np.sum(dt_vec[:self.L])

        v = []
        colors = []

        for i in range(len(self.series) - self.L):
            segment = self.series[i:i+self.L+1]
            delta_x_sum = np.sum(np.abs(np.diff(segment)))
            dt_sum = np.sum(dt_vec[i:i+self.L]) / time_scaling * self.L
            v.append(delta_x_sum / dt_sum)

            if np.all(segment <= 0.5):
                colors.append('green')
            elif np.all(segment > 0.5):
                colors.append('red')
            else:
                colors.append('orange')

        return self.series[:-self.L], np.array(v), np.array(colors)

    def _compute_low_distance_percentile(self):
        distances = np.sqrt(self.x**2 + self.v**2)
        threshold = np.quantile(distances, self.percentile)
        idx_candidates = np.where(distances <= threshold)[0]
        times_candidates = self.time[idx_candidates]

        return idx_candidates, times_candidates
    
    def _analyze_permanence(self):
        idx_candidates = self.idx_candidates
        idx_candidates = np.sort(idx_candidates)
        set_candidates = set(idx_candidates)
        permanence = []
        for t in idx_candidates:
            tau = 0
            while (t + 1 + tau) in set_candidates:
                tau += 1
            permanence.append(tau)
        
        return np.array(permanence)

    def plot_phase_trajectory_final(self,highlight=False,col=None,axs=None):
        if col is None:
            col = ["green", "red", "orange", "blue", "black"]

        created_fig = False
        if axs is None:
            fig = plt.figure(figsize=(4, 4))
            axs = fig.add_subplot(1, 1, 1)
            created_fig = True
        
        axs.set_xlabel(r'$\sigma_{{\,i}}$')
        axs.set_ylabel(rf'$v_{{\,i}}$')
        axs.set_title('Phase trajectory')
        # axs.set_xlim(-0.05, 0.55)
        # axs.set_ylim(-0.05, 0.55)
        axs.scatter(self.x[self.colors == 'green'], self.v[self.colors == 'green'],
                         color=col[0], s=10, alpha=0.6, zorder=5, label='Class 0')
        axs.scatter(self.x[self.colors == 'red'], self.v[self.colors == 'red'],
                         color=col[1], s=10, alpha=0.6, zorder=5, label='Class 1')
        axs.scatter(self.x[self.colors == 'orange'], self.v[self.colors == 'orange'],
                         color=col[2], s=10, alpha=0.6, zorder=5, label='Transition')
        axs.plot(self.x, self.v, color=col[4], alpha=0.2,
                      linestyle='dashed', linewidth=1, zorder=1)
        
        if highlight == True:
            axs.scatter(
                self.x[self.idx_candidates], self.v[self.idx_candidates],
                facecolors=col[3], s=10, zorder=1000, label=r'Candidates in $\mathcal{G}_q^\prime$'
            )

        # x_center = 0.88 * (axs.get_xlim()[0] + axs.get_xlim()[1])
        # y_center = 0.965 * (axs.get_ylim()[0] + axs.get_ylim()[1])
        # axs.text(
        #     x_center, y_center, rf"$q$ = {self.percentile*100:.0f}%",
        #     ha='center', va='center', zorder=10000,
        #     bbox=dict(facecolor='seagreen', alpha=0.3, boxstyle='round,pad=0.5')
        # )

        x_center = 0.99 * (axs.get_xlim()[0] + axs.get_xlim()[1])
        y_center = 0.965 * (axs.get_ylim()[0] + axs.get_ylim()[1])
        axs.text(
            x_center, y_center, rf"$w = {self.L}$",
            ha='right', va='center', zorder=10000,
            bbox=dict(facecolor='seagreen', alpha=0.3, boxstyle='round,pad=0.5')
        )

        axs.legend(loc='upper left',handletextpad=0,fontsize=8)
        plt.tight_layout()
        plt.show()

        if created_fig:
            plt.tight_layout()
            plt.show()

    def plot_time_series_with_permanence(self, axs=None):
        idx_candidates = self.idx_candidates
        permanence = self.permanence

        created_fig = False
        if axs is None:
            fig, ax1 = plt.subplots(figsize=(12, 5))
            created_fig = True
        else:
            ax1 = axs

        if not hasattr(ax1, 'twinx_axis'):
            ax2 = ax1.twinx()
            ax1.twinx_axis = ax2
        else:
            ax2 = ax1.twinx_axis

        dt = np.median(np.diff(self.time[idx_candidates])) if len(idx_candidates) > 1 else 1
        ax2.bar(self.time[idx_candidates], permanence, width=dt, color='seagreen', alpha=0.2)
        ax2.set_ylabel(r"Permanence time $\tau$", color='seagreen')
        ax2.set_ylim(-1, permanence.max() * 1.1)
        ax2.tick_params(axis='y', labelcolor='seagreen')

        ax1.plot(self.time, self.series, alpha=0.7)
        ax1.plot(self.time[idx_candidates], self.series[idx_candidates], '.', color='green', markersize=4)
        ax1.set_title("Sigmoid values")
        ax1.set_xlabel(r"$t_{{\,i}}$")
        ax1.set_ylabel(r"$\sigma_{{\,i}}$", color='black')
        ax1.tick_params(axis='y', labelcolor='black')

        ax1.figure.canvas.draw()

        x_center = 0.5 * (ax1.get_xlim()[0] + ax1.get_xlim()[1])
        disp_px = ax1.transData.transform((x_center, 0))
        y_on_ax2 = ax2.transData.inverted().transform(disp_px)[1]
        ymin2, ymax2 = ax2.get_ylim()
        ax2.set_ylim(ymin2 - y_on_ax2, ymax2 - y_on_ax2)

        if created_fig:
            plt.tight_layout()
            plt.show()
