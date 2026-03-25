/**
 * @file span.h
 * @author Ruilin Ye
 * @brief 
 * @version 0.1
 * @date 2022-11-30
 * 
 * @copyright Copyright (c) 2022
 * 
 */

#pragma once

//the span of index, used to slice the matrix
class span
{
public:
    int start;
    int end;

    const static int SPAN_INITIAL=-2;//default when not initialized
    const static int SPAN_ALL=-1;//across all values

    span() {
        start = SPAN_INITIAL; end = start;
    };

    span(int start, int end) {
        assert(start <= end);
        this->start = start; this->end = end;
    };

    bool is_initial() const
    {
        if ((start == SPAN_INITIAL) && (end == SPAN_INITIAL))
        {
            return false;
        }
        return true;
    };

    bool is_all() const
    {
        if ((start == SPAN_ALL) && (end == SPAN_ALL))
        {
            return true;
        }
        return false;
    };

    bool in(span& other) const //if other's span includes this
    {
        if ((other.start <= this->start) && (other.end >= this->end))
        {
            return true;
        }
        return false;
    };

    bool include(int num) const// in num>=start and num<=end
    {
        return ((num>=start) &&(num<=end));
    }

    int length() const
    {
        return end-start+1;
    };
    
};