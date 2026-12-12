package dev.priyam.traversal.client;

import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElement;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.util.ARGB;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.player.Input;

public class PolicyHud implements HudElement {

    private PolicyInput input;
    int boxW = 100;
    int boxH = 50;
    double keyPerc = 50; // percentage of box width taken up by keys

    // policy input bins for mouse hud
    private static final float[] BINS = {0.1f, 0.3f, 1f, 3f, 10f};

    // last rot and delta (from prev tick)
    private float lastYRot = 0;
    private float lastXRot = 0;
    private int lastTick = -1;
    private float dYaw = 0; // + is right
    private float dPitch = 0; // + is down



    private void renderKeys(GuiGraphicsExtractor graphics) {
        // dimensions autogen by my layout engine

        // label stuff
        Font font = Minecraft.getInstance().font;
        int labelColor = ARGB.color(255, 255, 255, 255);

        // inputs
        int W = graphics.guiWidth();
        int H = graphics.guiHeight();
        float keyPad = 5;
        float keyGap = 3;
        int keyColor = ARGB.color(150,79, 79, 79);
        int keyPressedColor = ARGB.color(150, 65,161,236);

        float gx1 = (float) (W - 10 - boxW + keyPerc*boxW/100);

        float grid1_x0 = W - 10 - boxW;
        float grid1_y0 = H - 10 - boxH;
        float grid1_x1 = gx1;
        float grid1_y1 = H + 24 - boxH;
        float grid1_cellW = (gx1 - W + 10 + boxW - 2*keyPad - 2*keyGap)/3;
        float grid1_cellH = 17 - keyPad - keyGap/2;
        java.util.function.IntFunction<Float> grid1_cellX = (i) -> W - 10 - boxW + keyPad + i*(grid1_cellW + keyGap);
        java.util.function.IntFunction<Float> grid1_cellY = (j) -> H - 10 - boxH + keyPad + j*(grid1_cellH + keyGap);

        float shift_x0 = W - 10 - boxW + keyPad;
        float shift_y0 = grid1_y1;
        float shift_x1 = (W - 10 - boxW + gx1 - keyGap)/2;
        float shift_y1 = H - 10 - keyPad;

        float jump_x0 = (keyGap + gx1 + W - 10 - boxW)/2;
        float jump_y0 = grid1_y1;
        float jump_x1 = gx1 - keyPad;
        float jump_y1 = H - 10 - keyPad;

        float keyA_x0 = grid1_cellX.apply(0);
        float keyA_y0 = grid1_cellY.apply(1);
        float keyA_x1 = grid1_cellX.apply(0) + grid1_cellW;
        float keyA_y1 = grid1_cellY.apply(1) + grid1_cellH;

        float keyS_x0 = grid1_cellX.apply(1);
        float keyS_y0 = grid1_cellY.apply(1);
        float keyS_x1 = grid1_cellX.apply(1) + grid1_cellW;
        float keyS_y1 = grid1_cellY.apply(1) + grid1_cellH;

        float keyD_x0 = grid1_cellX.apply(2);
        float keyD_y0 = grid1_cellY.apply(1);
        float keyD_x1 = grid1_cellX.apply(2) + grid1_cellW;
        float keyD_y1 = grid1_cellY.apply(1) + grid1_cellH;

        float keyW_x0 = grid1_cellX.apply(1);
        float keyW_y0 = grid1_cellY.apply(0);
        float keyW_x1 = grid1_x0 + grid1_x1 - grid1_cellX.apply(1);
        float keyW_y1 = grid1_cellY.apply(0) + grid1_cellH;

        float sprint_x0 = grid1_cellX.apply(0);
        float sprint_y0 = grid1_cellY.apply(0);
        float sprint_x1 = grid1_cellX.apply(0) + grid1_cellW;
        float sprint_y1 = grid1_cellY.apply(0) + grid1_cellH;


        boolean keyW = false;
        boolean keyA = false;
        boolean keyS = false;
        boolean keyD = false;
        boolean sprint = false;
        boolean shift = false;
        boolean jump = false;
        if (Minecraft.getInstance().player != null) {
            Input keyPresses = Minecraft.getInstance().player.input.keyPresses;
            keyW = keyPresses.forward();
            keyA = keyPresses.left();
            keyS = keyPresses.backward();;
            keyD = keyPresses.right();
            sprint = keyPresses.sprint();
            shift = keyPresses.shift();
            jump = keyPresses.jump();
        }

        fill(graphics, keyW_x0, keyW_y0, keyW_x1, keyW_y1, keyW ? keyPressedColor : keyColor);
        fill(graphics, keyA_x0, keyA_y0, keyA_x1, keyA_y1, keyA ? keyPressedColor : keyColor);
        fill(graphics, keyS_x0, keyS_y0, keyS_x1, keyS_y1, keyS ? keyPressedColor : keyColor);
        fill(graphics, keyD_x0, keyD_y0, keyD_x1, keyD_y1, keyD ? keyPressedColor : keyColor);
        fill(graphics, sprint_x0, sprint_y0, sprint_x1, sprint_y1, sprint ? keyPressedColor : keyColor);
        fill(graphics, shift_x0, shift_y0, shift_x1, shift_y1, shift ? keyPressedColor : keyColor);
        fill(graphics, jump_x0, jump_y0, jump_x1, jump_y1, jump ? keyPressedColor : keyColor);

        label(graphics, font, keyW_x0, keyW_y0, keyW_x1, keyW_y1, "W", labelColor);
        label(graphics, font, keyA_x0, keyA_y0, keyA_x1, keyA_y1, "A", labelColor);
        label(graphics, font, keyS_x0, keyS_y0, keyS_x1, keyS_y1, "S", labelColor);
        label(graphics, font, keyD_x0, keyD_y0, keyD_x1, keyD_y1, "D", labelColor);
        label(graphics, font, sprint_x0, sprint_y0, sprint_x1, sprint_y1, "Sp", labelColor);
        label(graphics, font, shift_x0, shift_y0, shift_x1, shift_y1, "Sn", labelColor);
        label(graphics, font, jump_x0, jump_y0, jump_x1, jump_y1, "Jmp", labelColor);
    }

    /**
     * graphics.fill for a rectangle to round floats to ints
     * makes it easier to use my layout engine without casting
     */
    private static void fill(GuiGraphicsExtractor graphics, float x0, float y0, float x1, float y1, int color) {
        graphics.fill(Math.round(x0), Math.round(y0), Math.round(x1), Math.round(y1), color);
    }

    /**
     * draw text centered in a box, same float corners as fill()
     */
    private static void label(GuiGraphicsExtractor graphics, Font font, float x0, float y0, float x1, float y1, String text, int color) {
        int midX = Math.round((x0 + x1) / 2);
        int topY = Math.round((y0 + y1) / 2 - font.lineHeight / 2f) + 1; // +1: glyphs sit high in their line
        graphics.centeredText(font, text, midX, topY, color);
    }

    /**
     * @param a angle in degrees
     * @return sin(a)
     */
    private double sin(double a) {
        return Math.sin(Math.toRadians(a));
    }

    /**
     * @param a angle in degrees
     * @return cos(a)
     */
    private double cos(double a) {
        return Math.cos(Math.toRadians(a));
    }

    private double tan(double a) {
        return Math.tan(Math.toRadians(a));
    }

    /**
     * internal helper to draw section via vertical/horizontal lines
     * meant to draw up to 90deg max of the circle, like from -45 to 45 or 45 to 135
     * @param t0 theta0
     * @param t1 theta1
     * @param quad what "quadrant" it's in; 1:{-45,45}, 2:{45,135}, 3:{135,225}, 4:{225,315}
     */
    private void drawFilledArcSection(
            GuiGraphicsExtractor graphics, int cx, int cy, float r0, float r1, float t0, float t1, int quad, int color
    ) {
        int sign = 1;
        switch (quad) {
            case 3: { // 135 to 225: mirror left-right (t -> 180 - t), then draw as quad 1 on the other side
                float m0 = 180 - t1, m1 = 180 - t0;
                t0 = m0;
                t1 = m1;
                sign = -1;
            } // fall through
            case 1: { // -45 to 45, horizontal lines
                double ext1 = r1 * sin(t0);
                double ext2 = r1 * sin(t1);
                double minY = Math.min(ext1, ext2);
                double maxY = Math.max(ext1, ext2);
                for (int y = (int) minY; y <= maxY; y++) {
                    double lbound = Math.max(y / tan(t0), y / tan(t1));
                    double lboundCircSq = r0 * r0 - y * y;
                    if (lboundCircSq >= 0) {
                        lbound = Math.max(Math.sqrt(lboundCircSq), lbound);
                    }
                    double uboundSq = r1 * r1 - y * y;
                    if (uboundSq < 0) {
                        return;
                    }
                    double ubound = Math.sqrt(uboundSq);
                    graphics.horizontalLine(cx + sign * (int) lbound, cx + sign * (int) ubound, cy - y, color);
                }
                break;
            }
            case 4: { // 225 to 315: mirror top-bottom (t -> 360 - t), then draw as quad 2 on the other side
                float m0 = 360 - t1, m1 = 360 - t0;
                t0 = m0;
                t1 = m1;
                sign = -1;
            } // fall through
            case 2: { // 45 to 135, vertical lines: quad 1 with x and y swapped (t -> 90 - t)
                double ext1 = r1 * cos(t0);
                double ext2 = r1 * cos(t1);
                double minX = Math.min(ext1, ext2);
                double maxX = Math.max(ext1, ext2);
                for (int x = (int) minX; x <= maxX; x++) {
                    double lbound = Math.max(x / tan(90 - t0), x / tan(90 - t1));
                    double lboundCircSq = r0 * r0 - x * x;
                    if (lboundCircSq >= 0) {
                        lbound = Math.max(Math.sqrt(lboundCircSq), lbound);
                    }
                    double uboundSq = r1 * r1 - x * x;
                    if (uboundSq < 0) {
                        return;
                    }
                    double ubound = Math.sqrt(uboundSq);
                    int ya = cy - sign * (int) lbound;
                    int yb = cy - sign * (int) ubound;
                    graphics.fill(cx + x, Math.min(ya, yb), cx + x + 1, Math.max(ya, yb) + 1, color);
                }
                break;
            }
        }
    }

    /**
     * draw a filled arc, between inner/outer radii and start/end angles
     * angles in degrees, ccw from +x, t1 >= t0
     * @param graphics graphics thing
     * @param cx center x
     * @param cy center y
     * @param r0 inner radius of arc
     * @param r1 outer radius of arc
     * @param t0 start angle
     * @param t1 end angle
     */
    private void drawFilledArc(GuiGraphicsExtractor graphics, int cx, int cy, float r0, float r1, float t0, float t1, int color) {
        int r = (int) Math.ceil(r1);
        float span = t1 - t0;
        for (int y = -r; y <= r; y++) {
            int runStart = 0;
            boolean inRun = false;
            // goes one past the right edge, so a run that reaches the edge still gets closed
            for (int x = -r; x <= r + 1; x++) {
                boolean inside = false;
                if (x <= r) {
                    int ox = x, oy = y;
                    if (Math.abs(x) >= Math.abs(y)) {
                        ox += x >= 0 ? 1 : -1;
                    } else {
                        oy += y >= 0 ? 1 : -1;
                    }

                    boolean withinOuter = x * x + y * y <= r1 * r1;
                    boolean beyondInner = ox * ox + oy * oy > r0 * r0;
                    if (withinOuter && beyondInner) {
                        double angle = Math.toDegrees(Math.atan2(oy, ox));
                        // how far past t0 this pixel is, wrapped into 0..360
                        double fromStart = ((angle - t0) % 360 + 360) % 360;
                        inside = fromStart <= span;
                    }
                }

                if (inside && !inRun) {
                    runStart = x;
                    inRun = true;
                } else if (!inside && inRun) {
                    graphics.fill(cx + runStart, cy - y, cx + x, cy - y + 1, color);
                    inRun = false;
                }
            }
        }
    }

    /**
     * which ring a turn speed belongs to
     * @param degPerTick turn speed, either sign
     * @return 0 for no movement, 1..5 for the bins
     */
    private static int ring(float degPerTick) {
        float size = Math.abs(degPerTick);
        int ring = 0;
        for (int i = 0; i < BINS.length; i++) {
            // partially in a bin still counts for manual mouse movement
            if (size >= BINS[i] * 0.6f) {
                ring = i + 1;
            }
        }
        return ring;
    }

    /**
     * work out yaw/pitch as degrees per tick, from how far player rotated since last tick
     * runs every frame, but only updates when game tick has moved on
     */
    private void updateMouseDelta(LocalPlayer player) {
        int ticks = player.tickCount - lastTick;
        if (lastTick < 0 || ticks < 0) {
            // init
            dYaw = 0;
            dPitch = 0;
        } else if (ticks > 0) {
            dYaw = Mth.wrapDegrees(player.getYRot() - lastYRot) / ticks;
            dPitch = (player.getXRot() - lastXRot) / ticks;
        } else {
            return; // same tick as last frame
        }
        lastYRot = player.getYRot();
        lastXRot = player.getXRot();
        lastTick = player.tickCount;
    }


    private void renderMouse(GuiGraphicsExtractor graphics) {

        if (Minecraft.getInstance().player != null) {
            updateMouseDelta(Minecraft.getInstance().player);
        }

        int cx = (int) (graphics.guiWidth() - 10 - ((1-(keyPerc/100))*boxW)/2);
        int cy = graphics.guiHeight() - 10 - boxH/2;

        int offColor = ARGB.color(120, 79, 79, 79);
        int[] onColors = {
                ARGB.color(150,255,255,255),
                ARGB.color(150,181,213,230),
                ARGB.color(150,148,204,232),
                ARGB.color(150,110,193,235),
                ARGB.color(150,65,161,236),
                ARGB.color(150,24,131,237)
        };

        int centerR = 3;    // radius of the middle circle
        int ringW = 4;      // each ring + gap after it
        int gapDeg = 3;     // trimmed off each end of wedge for diagonal lines

        // wedges go right, up, left, down (0, 90, 180, 270 deg). how many rings each one lights
        int turnRings = ring(dYaw);
        int lookRings = ring(dPitch);
        int[] lit = {
                dYaw > 0 ? turnRings : 0,   // right
                dPitch < 0 ? lookRings : 0,   // up
                dYaw < 0 ? turnRings : 0,   // left
                dPitch > 0 ? lookRings : 0,   // down
        };

        // 5 outer rings * 4 wedges
        for (int wedge = 0; wedge < 4; wedge++) {
            float mid = wedge * 90;
            for (int i = 0; i < BINS.length; i++) {
                float r0 = centerR + 3 + i * ringW;
                float r1 = r0 + ringW - 2;
                int color = i < lit[wedge] ? (i<=onColors.length ? onColors[i] : onColors[onColors.length-1]) : offColor;
                drawFilledArc(graphics, cx, cy, r0, r1, mid - 45 + gapDeg, mid + 45 - gapDeg, color);
            }
        }

        // innermost ring for 0 movement, always on
        drawFilledArc(graphics, cx, cy, 0, centerR, 0, 360, onColors[0]);

    }

    @Override
    public void extractRenderState(GuiGraphicsExtractor graphics, DeltaTracker deltaTracker) {

        int width = graphics.guiWidth();
        int height = graphics.guiHeight();
//        graphics.fill(width-boxW-10, height-boxH-10, width-10, height-10, -1);
        renderKeys(graphics);
        renderMouse(graphics);
    }
}
